"""Compare review fractions against an unchanged development pilot."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean

import torch
from threadpoolctl import threadpool_limits

import run_label_budget_pilot as pilot
from audit_iwildcam import read_archive


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'reports' / 'label-budget-pilot-v01.json'
REVIEW_PERCENTAGES = (10, 25, 50)


def load_reference(archive, weights):
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    protocol = json.loads(pilot.PROTOCOL_PATH.read_text(encoding='utf-8'))
    if protocol != reference['protocol'] or pilot.sha256(pilot.PROTOCOL_PATH) != reference['protocol_sha256']:
        raise ValueError('The current pilot protocol differs from the original run')
    for kind, filename in {'pilot': 'run_label_budget_pilot.py', 'data_audit': 'audit_iwildcam.py'}.items():
        if pilot.sha256(Path(__file__).with_name(filename)) != reference['code_sha256'][kind]:
            raise ValueError(f'The current {kind} implementation differs from the original run')
    if pilot.sha256(archive) != reference['archive_sha256'] or pilot.sha256(weights) != reference['weights_sha256']:
        raise ValueError('Archive or weights differ from the original run')
    return protocol, reference


def run_outcomes(camera):
    return [camera['no_adaptation'], camera['uncertainty'], *camera['random_runs']]


def verify_review_change(smaller, larger):
    if [row['camera'] for row in smaller] != [row['camera'] for row in larger]:
        raise ValueError('The review fraction changed which cameras were evaluated')
    for small, large in zip(smaller, larger, strict=True):
        if (small['early_series'], small['later_series']) != (large['early_series'], large['later_series']):
            raise ValueError('The review fraction changed which series were evaluated')
        for restricted, expanded in zip(run_outcomes(small), run_outcomes(large), strict=True):
            if (restricted.get('selected_series'), restricted.get('seed')) != (
                    expanded.get('selected_series'), expanded.get('seed')):
                raise ValueError('The review fraction changed the annotation selection')
            if (restricted['positives'] != expanded['positives']
                    or restricted['reviewed'] > expanded['reviewed']
                    or restricted['missed'] < expanded['missed']):
                raise ValueError('Miss counts violate the fixed-ranking review comparison')


def budget_summary(rows, percentage):
    breakdown = []
    for row in rows:
        chosen = row['uncertainty']
        random_misses = [run['missed'] for run in row['random_runs']]
        positives = chosen['positives']
        expected_reviewed = (percentage * row['later_series']) // 100
        minimum = max(0, positives - expected_reviewed)
        for outcome in run_outcomes(row):
            if (outcome['reviewed'] != expected_reviewed or outcome['positives'] != positives
                    or not minimum <= outcome['missed'] <= min(positives, row['later_series'] - expected_reviewed)):
                raise ValueError(f'Inconsistent review or miss count for camera {row["camera"]}')
        distance = (chosen['missed'] - mean(map(Fraction, random_misses))) / positives if positives else None
        breakdown.append({
            'camera': row['camera'], 'late_series': row['later_series'], 'positives': positives,
            'reviewed': expected_reviewed, 'minimum_misses': minimum,
            'uncertainty_misses': chosen['missed'], 'random_misses': random_misses,
            'base_misses': row['no_adaptation']['missed'],
            'any_random_differs': any(missed != chosen['missed'] for missed in random_misses),
            'all_adapted_at_minimum': max(chosen['missed'], *random_misses) == minimum,
            'paired_difference': float(distance) if distance is not None else None,
        })

    defined = [row for row in breakdown if row['positives']]
    counts = [row['paired_difference'] for row in defined]
    return pilot.summarize(rows) | {
        'cameras_with_any_random_difference': sum(row['any_random_differs'] for row in defined),
        'cameras_above_minimum_in_any_adapted_run': sum(not row['all_adapted_at_minimum'] for row in defined),
        'cameras_all_adapted_at_minimum': sum(row['all_adapted_at_minimum'] for row in defined),
        'mean_minimum_miss_rate': float(mean(Fraction(row['minimum_misses'], row['positives'])
                                             for row in defined)) if defined else None,
        'uncertainty_lower_equal_higher': [sum(delta < 0 for delta in counts),
                                           sum(delta == 0 for delta in counts),
                                           sum(delta > 0 for delta in counts)],
        'reviewed_series_total': sum(row['reviewed'] for row in breakdown),
        'cameras_detail': breakdown,
    }


def select_budget(summaries):
    return max((10, 25), key=lambda percentage: (
        summaries[percentage]['cameras_with_any_random_difference'],
        summaries[percentage]['cameras_above_minimum_in_any_adapted_run'],
        percentage,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a fresh path')

    protocol, reference = load_reference(args.archive, args.weights)
    print('Reading the verified archive index', flush=True)
    _, tables = read_archive(args.archive)
    cameras, _ = pilot.read_pilot_captures(tables)
    source, development = pilot.choose_inputs(cameras, protocol)
    captures = source + [series for early, later in development.values() for series in (*early, *later)]
    torch.set_num_threads(4)
    vectors, frame_count = pilot.extract_features(args.archive, args.weights, captures, protocol)
    if frame_count != reference['data_used']['encoded_frames'] or len(source) != reference['data_used']['source_series']:
        raise ValueError('The processed inputs do not match the reference run')

    by_percentage = {}
    with threadpool_limits(limits=1):
        for percentage in REVIEW_PERCENTAGES:
            print(f'Evaluating a {percentage}% review budget', flush=True)
            by_percentage[percentage] = pilot.compare(source, development, vectors,
                                                       protocol | {'review_fraction': percentage / 100})
    if by_percentage[50] != reference['cameras']:
        raise ValueError('The 50% review replay does not match the original per-camera results')
    for smaller, larger in zip(REVIEW_PERCENTAGES[:-1], REVIEW_PERCENTAGES[1:], strict=True):
        verify_review_change(by_percentage[smaller], by_percentage[larger])
    summaries = {percentage: budget_summary(rows, percentage) for percentage, rows in by_percentage.items()}
    report = {
        'analysis': 'development_review_budget_sensitivity_v01',
        'reference_report_sha256': pilot.sha256(REFERENCE),
        'pilot_protocol_sha256': reference['protocol_sha256'],
        'analysis_code_sha256': pilot.sha256(Path(__file__)),
        'archive_sha256': reference['archive_sha256'], 'weights_sha256': reference['weights_sha256'],
        'source_series': len(source), 'encoded_frames': frame_count,
        'development_split': 'val', 'control_50_percent_replayed': True,
        'chosen_review_percentage': select_budget(summaries), 'review_percentages': summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='\n') as file:
        file.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
