"""Evaluate the fixed label-budget protocol on the reserved WILDS cameras."""

import argparse
import csv
import io
import json
import random
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import run_label_budget_pilot as pilot
from audit_iwildcam import fixed_count_partition, read_archive
from check_review_budgets import load_reference


ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / 'reports' / 'iwildcam-data-audit.json'
SENSITIVITY_PATH = ROOT / 'reports' / 'review-budget-sensitivity-v01.json'
REVIEW_PERCENTAGES = (25, 50)


def read_reserved_cameras(tables):
    categories = csv.DictReader(io.StringIO(tables['categories.csv'], newline=''))
    labels = {row['y']: row['name'].strip().casefold() for row in categories if row['y']}
    metadata = csv.DictReader(io.StringIO(tables['metadata.csv'], newline=''))
    frames = defaultdict(list)
    for row in metadata:
        if row['split'] != 'test':
            continue
        timestamp = datetime.strptime(row['datetime'], '%Y-%m-%d %H:%M:%S.%f')
        animal = labels[row['y']] not in pilot.NEGATIVE_NAMES
        frames[row['location_remapped'], row['sequence_remapped']].append((timestamp, row['filename'], animal))

    cameras = defaultdict(list)
    for (camera, sequence), series_frames in frames.items():
        cameras[camera].append(pilot.Capture(sequence, tuple(sorted(series_frames))))
    return cameras


def partition_reserved_cameras(cameras, protocol, audit):
    count = protocol['candidate_series_per_camera']
    minimum = protocol['minimum_later_series']
    expected = {row['camera']: row['later_series']
                for row in audit['fixed_early_series_selection']['label_free_candidates']['test']['cameras']
                if row['early_series'] == count and row['later_series'] >= minimum}
    held_out = {}
    for camera, series in sorted(cameras.items()):
        early, late, _ = fixed_count_partition(series, count)
        if len(early) == count and len(late) >= minimum:
            held_out[camera] = (early, late)
    if len(expected) != 15 or {camera: len(late) for camera, (_, late) in held_out.items()} != expected:
        raise ValueError('The reserved cameras or series counts do not match the data audit')
    return held_out


def score_rankings(scores, series_ids, truth):
    outcomes = {str(percent): pilot.measure_misses(scores, series_ids, truth, percent / 100)
                for percent in REVIEW_PERCENTAGES}
    positives = int(truth.sum())
    for outcome in outcomes.values():
        outcome['minimum_misses'] = max(0, positives - outcome['reviewed'])
    average_precision = float(average_precision_score(truth, scores)) if 0 < positives < len(truth) else None
    return {'outcomes': outcomes, 'average_precision': average_precision, 'scores': list(map(float, scores))}


def evaluate(cameras, source, vectors, protocol):
    def matrix(captures):
        return np.asarray([vectors[item.series_id] for item in captures], dtype=np.float64)

    train_x = matrix(source)
    train_y = np.array([item.label for item in source])
    scaler = StandardScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    base = pilot.fit_head(train_x, train_y)
    budget = protocol['annotation_budget']
    share = protocol['target_fit_weight_share']
    weights = np.concatenate((np.ones(len(train_y)), np.full(budget, len(train_y) * share / ((1 - share) * budget))))
    results = []

    for camera, (early, later) in cameras.items():
        early_x = scaler.transform(matrix(early))
        late_x = scaler.transform(matrix(later))
        early_ids = [item.series_id for item in early]
        late_ids = [item.series_id for item in later]
        truth = np.array([item.label for item in later])

        def adapted(selected):
            requested_labels = [early[index].label for index in selected]
            model = pilot.fit_head(np.concatenate((train_x, early_x[selected])),
                                   np.concatenate((train_y, requested_labels)), weights)
            outcome = score_rankings(model.predict_proba(late_x)[:, 1], late_ids, truth)
            return outcome | {'selected_series': [early_ids[index] for index in selected]}

        order = pilot.rank(base.predict_proba(early_x)[:, 1], early_ids, uncertainty=True)
        uncertainty = adapted(order[:budget])
        random_runs = []
        for seed in protocol['random_seeds']:
            selection = random.Random(f'{seed}:{camera}').sample(range(len(early)), budget)
            random_runs.append(adapted(selection) | {'seed': seed})
        results.append({'camera': camera, 'early_series': early_ids, 'later_series': late_ids,
                        'later_truth': truth.tolist(), 'uncertainty': uncertainty, 'random_runs': random_runs,
                        'no_adaptation': score_rankings(base.predict_proba(late_x)[:, 1], late_ids, truth)})
        print(f'Evaluated {len(results)} / {len(cameras)} cameras', flush=True)
    return results


def verify_development_replay(replayed, baseline, sensitivity):
    prior_by_camera = {row['camera']: row for row in baseline['cameras']}
    sensitivity_by_camera = {row['camera']: row for row in sensitivity['review_percentages']['25']['cameras_detail']}
    if {row['camera'] for row in replayed} != prior_by_camera.keys() or prior_by_camera.keys() != sensitivity_by_camera.keys():
        raise ValueError('The development control used a different set of cameras')
    for row in replayed:
        prior = prior_by_camera[row['camera']]
        if row['early_series'] != prior['early_series'] or len(row['later_series']) != prior['later_series']:
            raise ValueError(f'The development inputs changed for camera {row["camera"]}')
        runs = [row['no_adaptation'], row['uncertainty'], *row['random_runs']]
        baseline_runs = [prior['no_adaptation'], prior['uncertainty'], *prior['random_runs']]
        for run, old in zip(runs, baseline_runs, strict=True):
            outcome = run['outcomes']['50']
            if (any(outcome[key] != old[key] for key in ('reviewed', 'positives', 'missed'))
                    or (run.get('selected_series'), run.get('seed')) != (old.get('selected_series'), old.get('seed'))):
                raise ValueError(f'The 50% development control changed for camera {row["camera"]}')
        expected_25 = sensitivity_by_camera[row['camera']]
        expected_misses = [expected_25['base_misses'], expected_25['uncertainty_misses'], *expected_25['random_misses']]
        if [run['outcomes']['25']['missed'] for run in runs] != expected_misses:
            raise ValueError(f'The 25% development control changed for camera {row["camera"]}')


def mean_if_defined(values):
    return float(mean(values)) if values else None


def summarize(results, percent):
    key = str(percent)
    uncertainty, random, base, minimum = [], [], [], []
    any_difference, all_at_minimum = 0, 0
    for row in results:
        u = row['uncertainty']['outcomes'][key]
        positives = u['positives']
        if not positives:
            continue
        r_counts = [run['outcomes'][key]['missed'] for run in row['random_runs']]
        uncertainty.append(Fraction(u['missed'], positives))
        random.append(Fraction(sum(r_counts), positives * len(r_counts)))
        base.append(Fraction(row['no_adaptation']['outcomes'][key]['missed'], positives))
        minimum.append(Fraction(u['minimum_misses'], positives))
        any_difference += any(missed != u['missed'] for missed in r_counts)
        all_at_minimum += max(u['missed'], *r_counts) == u['minimum_misses']
    differences = [u - r for u, r in zip(uncertainty, random, strict=True)]
    return {'cameras_with_positive_later_series': len(uncertainty),
            'reviewed_series_total': sum(row['uncertainty']['outcomes'][key]['reviewed'] for row in results),
            'mean_uncertainty_miss_rate': mean_if_defined(uncertainty), 'mean_random_miss_rate': mean_if_defined(random),
            'mean_no_adaptation_miss_rate': mean_if_defined(base), 'mean_minimum_miss_rate': mean_if_defined(minimum),
            'mean_paired_miss_rate_difference': mean_if_defined(differences),
            'uncertainty_lower_equal_higher': [sum(value < 0 for value in differences),
                                               sum(value == 0 for value in differences),
                                               sum(value > 0 for value in differences)],
            'cameras_with_any_random_difference': any_difference, 'cameras_all_adapted_at_minimum': all_at_minimum}


def summarize_ranking(results):
    mixed = [row for row in results if row['uncertainty']['average_precision'] is not None]
    uncertainty = [row['uncertainty']['average_precision'] for row in mixed]
    random = [mean(run['average_precision'] for run in row['random_runs']) for row in mixed]
    base = [row['no_adaptation']['average_precision'] for row in mixed]
    return {'cameras_with_both_labels': len(mixed), 'mean_uncertainty': mean_if_defined(uncertainty),
            'mean_random': mean_if_defined(random), 'mean_no_adaptation': mean_if_defined(base),
            'mean_paired_difference': mean_if_defined([u - r for u, r in zip(uncertainty, random, strict=True)])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a fresh path')

    protocol, reference = load_reference(args.archive, args.weights)
    sensitivity = json.loads(SENSITIVITY_PATH.read_text(encoding='utf-8'))
    audit = json.loads(AUDIT_PATH.read_text(encoding='utf-8'))
    if (sensitivity['chosen_review_percentage'] != REVIEW_PERCENTAGES[0]
            or sensitivity['pilot_protocol_sha256'] != reference['protocol_sha256']
            or audit['archive_sha256'] != reference['archive_sha256']):
        raise ValueError('The audit and chosen review budget do not match the fixed protocol')
    print('Reading the verified archive index', flush=True)
    _, tables = read_archive(args.archive)
    cameras, _ = pilot.read_pilot_captures(tables)
    source, development = pilot.choose_inputs(cameras, protocol)
    reserved = read_reserved_cameras(tables)
    if reserved.keys() & (cameras['train'].keys() | cameras['val'].keys()):
        raise ValueError('Reserved cameras overlap with training or development cameras')
    held_out = partition_reserved_cameras(reserved, protocol, audit)
    captures = source + [series for early, later in (development | held_out).values() for series in (*early, *later)]
    torch.set_num_threads(4)
    vectors, frame_count = pilot.extract_features(args.archive, args.weights, captures, protocol)
    with threadpool_limits(limits=1):
        print('Replaying the development control', flush=True)
        verify_development_replay(evaluate(development, source, vectors, protocol), reference, sensitivity)
        print('Starting the reserved-camera evaluation', flush=True)
        results = evaluate(held_out, source, vectors, protocol)

    report = {'evaluation': 'held_out_label_budget_v01', 'reserved_split': 'test', 'development_control_replayed': True,
              'primary_review_percent': REVIEW_PERCENTAGES[0], 'reference_review_percent': REVIEW_PERCENTAGES[1],
              'archive_sha256': reference['archive_sha256'], 'weights_sha256': reference['weights_sha256'],
              'pilot_protocol_sha256': reference['protocol_sha256'], 'sensitivity_sha256': pilot.sha256(SENSITIVITY_PATH),
              'audit_sha256': pilot.sha256(AUDIT_PATH), 'evaluation_code_sha256': pilot.sha256(Path(__file__)),
              'source_series': len(source), 'encoded_frames_including_development_control': frame_count,
              'data_used': {'cameras': len(results), 'later_series': sum(len(row['later_series']) for row in results),
                            'positive_later_series': sum(sum(row['later_truth']) for row in results)},
              'review_percentages': {str(percent): summarize(results, percent) for percent in REVIEW_PERCENTAGES},
              'average_precision': summarize_ranking(results), 'cameras': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='\n') as file:
        file.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
