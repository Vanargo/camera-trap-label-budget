"""Recalculate held-out results from the report's scores using standard Python."""

import argparse
import json
from fractions import Fraction
from itertools import groupby
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected):
    if expected is None:
        return actual is None
    return actual is not None and isclose(actual, float(expected), rel_tol=0, abs_tol=1e-12)


def measure_order(scores, ids, truth):
    require(len(scores) == len(ids) == len(truth), 'Scores, series IDs and labels must align')
    require(all(isfinite(score) and 0 <= score <= 1 for score in scores), 'Invalid probability in report')
    observations = sorted(zip(scores, ids, truth, strict=True), key=lambda row: (-row[0], row[1]))
    positives = sum(truth)
    measures = {}
    for percentage in (25, 50):
        reviewed = len(observations) * percentage // 100
        missed = positives - sum(row[2] for row in observations[:reviewed])
        measures[str(percentage)] = {'reviewed': reviewed, 'positives': positives, 'missed': missed,
                                     'minimum_misses': max(0, positives - reviewed),
                                     'miss_rate': Fraction(missed, positives) if positives else None}
    if positives == 0 or positives == len(truth):
        return measures, None

    # Each tied-score group changes recall in one step.
    ap = Fraction()
    seen = positives_seen = 0
    for _, tied in groupby(observations, key=lambda row: row[0]):
        group = list(tied)
        positive_count = sum(row[2] for row in group)
        seen += len(group)
        positives_seen += positive_count
        ap += Fraction(positive_count, positives) * Fraction(positives_seen, seen)
    return measures, ap


def verify_camera(row):
    camera = row['camera']
    early, ids, truth = row['early_series'], row['later_series'], row['later_truth']
    require(len(early) == len(set(early)) == 40 and len(ids) == len(set(ids)) >= 50
            and not set(early).intersection(ids), f'Unexpected series on camera {camera}')
    require(set(truth) <= {0, 1}, f'Unexpected label on camera {camera}')
    require([run['seed'] for run in row['random_runs']] == list(range(1101, 1111)),
            f'Unexpected random repeats on camera {camera}')
    for run in [row['uncertainty'], *row['random_runs']]:
        selected = run['selected_series']
        require(len(selected) == len(set(selected)) == 20 and set(selected) <= set(early),
                f'Unexpected annotation request on camera {camera}')

    recalculated = []
    for run in [row['no_adaptation'], row['uncertainty'], *row['random_runs']]:
        misses, ranking = measure_order(run['scores'], ids, truth)
        for percentage, calculated in misses.items():
            require(all(equal(run['outcomes'][percentage][name], value) for name, value in calculated.items()),
                    f'Different {percentage}% result on camera {camera}')
        require(equal(run['average_precision'], ranking), f'Different average precision on camera {camera}')
        recalculated.append((misses, ranking))
    return recalculated


def verify_report(report):
    cameras = report['cameras']
    require(report['reserved_split'] == 'test' and report['primary_review_percent'] == 25
            and report['reference_review_percent'] == 50 and report['development_control_replayed'],
            'Unexpected evaluation design')
    require(len(cameras) == len({row['camera'] for row in cameras}) == report['data_used']['cameras'] == 15,
            'Unexpected camera count')
    require(sum(len(row['later_series']) for row in cameras) == report['data_used']['later_series']
            and sum(sum(row['later_truth']) for row in cameras) == report['data_used']['positive_later_series'],
            'Unexpected series and class counts')
    recalculated = [verify_camera(row) for row in cameras]

    for pct in ('25', '50'):
        outcomes = [[misses[pct] for misses, _ in row] for row in recalculated]
        defined = [row for row in outcomes if row[0]['positives']]
        base = [row[0]['miss_rate'] for row in defined]
        uncertain = [row[1]['miss_rate'] for row in defined]
        random = [mean(run['miss_rate'] for run in row[2:]) for row in defined]
        delta = [u - r for u, r in zip(uncertain, random, strict=True)]
        expected = report['review_percentages'][pct]
        outputs = {'mean_no_adaptation_miss_rate': base, 'mean_uncertainty_miss_rate': uncertain,
                   'mean_random_miss_rate': random, 'mean_paired_miss_rate_difference': delta,
                   'mean_minimum_miss_rate': [Fraction(row[0]['minimum_misses'], row[0]['positives']) for row in defined]}
        require(all(equal(expected[name], mean(values) if values else None) for name, values in outputs.items()),
                f'Different aggregate for {pct}% review')
        require(expected['cameras_with_positive_later_series'] == len(defined)
                and expected['reviewed_series_total'] == sum(row[0]['reviewed'] for row in outcomes)
                and expected['uncertainty_lower_equal_higher'] == [sum(x < 0 for x in delta), delta.count(0), sum(x > 0 for x in delta)]
                and expected['cameras_with_any_random_difference'] == sum(len({run['missed'] for run in row[1:]}) > 1 for row in defined)
                and expected['cameras_all_adapted_at_minimum'] == sum(all(run['missed'] == row[0]['minimum_misses'] for run in row[1:]) for row in defined),
                f'Different camera counts for {pct}% review')

    ranking_rows = [[score for _, score in row] for row in recalculated if row[0][1] is not None]
    baselines = [row[0] for row in ranking_rows]
    uncertainty = [row[1] for row in ranking_rows]
    random = [mean(row[2:]) for row in ranking_rows]
    values = {'mean_no_adaptation': baselines, 'mean_uncertainty': uncertainty, 'mean_random': random,
              'mean_paired_difference': [u - r for u, r in zip(uncertainty, random, strict=True)]}
    ranking = report['average_precision']
    require(ranking['cameras_with_both_labels'] == len(ranking_rows)
            and all(equal(ranking[name], mean(data) if data else None) for name, data in values.items()),
            'Different aggregate average precision')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    verify_report(json.loads(args.report.read_text(encoding='utf-8')))
    print('Verified 15 cameras, review outcomes, average precision and aggregates from stored scores.')


if __name__ == '__main__':
    main()
