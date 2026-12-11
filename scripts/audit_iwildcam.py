"""Check whether iWildCam v2 supports a chronological new-camera experiment."""

import argparse
import csv
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath


EARLY_DAYS = 30
OTHER_EARLY_WINDOWS = (15, 60)
MIN_EARLY_SERIES = 40
MIN_LATER_SERIES = 100
OTHER_LATER_MINIMUM = 50
NEW_CAMERA_SPLITS = ('val', 'test')
EXPECTED_SPLITS = {'train', 'id_val', 'id_test', *NEW_CAMERA_SPLITS}


@dataclass
class Series:
    camera: str
    split: str
    first: datetime
    last: datetime


def read_archive(path):
    images = set()
    tables = {}
    with tarfile.open(path, 'r|gz', bufsize=1024 * 1024) as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name)
            if name.parent == PurePosixPath('train') and name.suffix.lower() == '.jpg':
                if name.name in images or member.size == 0:
                    raise ValueError(f'Duplicate or empty image in archive: {name}')
                images.add(name.name)
            if name in (PurePosixPath('metadata.csv'), PurePosixPath('categories.csv')):
                if name.name in tables:
                    raise ValueError(f'Duplicate table in archive: {name}')
                with archive.extractfile(member) as file:
                    tables[name.name] = file.read().decode('utf-8-sig')
    return images, tables


def audit_metadata(images, metadata, category_ids):
    indexed_images = set()
    used_labels = set()
    cameras = defaultdict(set)
    series_by_id = {}
    split_images = Counter()
    first_frame = None
    last_frame = None

    rows = csv.DictReader(io.StringIO(metadata, newline=''))
    required = {'filename', 'y', 'split', 'location_remapped', 'sequence_remapped', 'datetime'}
    if not required.issubset(rows.fieldnames or []):
        raise ValueError(f'Unexpected metadata columns: {rows.fieldnames}')

    for row in rows:
        filename = row['filename']
        if filename in indexed_images or filename not in images:
            raise ValueError(f'Duplicate or missing image in metadata: {filename}')
        indexed_images.add(filename)
        label = row['y']
        if label not in category_ids:
            raise ValueError(f'No category for label {label!r} in {filename}')
        used_labels.add(label)
        camera = row['location_remapped']
        split = row['split']
        sequence = row['sequence_remapped']
        timestamp = datetime.strptime(row['datetime'], '%Y-%m-%d %H:%M:%S.%f')
        if not camera or not sequence or split not in EXPECTED_SPLITS:
            raise ValueError(f'Invalid assignment for {filename}')
        cameras[split].add(camera)
        split_images[split] += 1
        first_frame = timestamp if first_frame is None else min(first_frame, timestamp)
        last_frame = timestamp if last_frame is None else max(last_frame, timestamp)

        current = series_by_id.setdefault(sequence, Series(camera, split, timestamp, timestamp))
        if (current.camera, current.split) != (camera, split):
            raise ValueError(f'Series {sequence} spans multiple cameras or splits')
        current.first = min(current.first, timestamp)
        current.last = max(current.last, timestamp)

    if set(cameras) != EXPECTED_SPLITS:
        raise ValueError(f'Unexpected splits: {sorted(cameras)}')
    if cameras['train'] & (cameras['val'] | cameras['test']) or cameras['val'] & cameras['test']:
        raise ValueError('New-camera groups overlap with each other or the training cameras')
    return {
        'metadata_images': len(indexed_images),
        'archive_images_absent_from_metadata': len(images - indexed_images),
        'labels_used': len(used_labels),
        'first_frame': first_frame.isoformat(),
        'last_frame': last_frame.isoformat(),
        'by_split': {
            split: {'images': split_images[split], 'cameras': len(cameras[split])}
            for split in sorted(cameras)
        },
    }, series_by_id


def new_camera_series(series_by_id):
    by_split_and_camera = defaultdict(list)
    for series in series_by_id.values():
        if series.split in NEW_CAMERA_SPLITS:
            by_split_and_camera[series.split, series.camera].append(series)
    return by_split_and_camera


def chronological_candidates(by_split_and_camera, early_days):
    summary = {split: {'eligible': 0, 'too_few_early': 0, 'too_few_later': 0,
                       'cameras_with_boundary_crossings': 0, 'cameras': []}
               for split in NEW_CAMERA_SPLITS}
    for (split, camera), sequences in sorted(by_split_and_camera.items()):
        origin = min(sequence.first for sequence in sequences)
        cutoff = origin + timedelta(days=early_days)
        early = sum(sequence.last < cutoff for sequence in sequences)
        later = sum(sequence.first >= cutoff for sequence in sequences)
        crossing = len(sequences) - early - later
        eligible = early >= MIN_EARLY_SERIES and later >= MIN_LATER_SERIES
        group = summary[split]
        group['eligible'] += eligible
        group['too_few_early'] += early < MIN_EARLY_SERIES
        group['too_few_later'] += later < MIN_LATER_SERIES
        group['cameras_with_boundary_crossings'] += crossing > 0
        group['cameras'].append({'camera': camera, 'first_frame': origin.isoformat(),
                                 'cutoff': cutoff.isoformat(), 'early_series': early,
                                 'later_series': later, 'crossing_series': crossing,
                                 'eligible': eligible})
    return summary


def fixed_count_partition(sequences, early_count):
    ordered = sorted(sequences, key=lambda sequence: (sequence.first, sequence.last))
    early = ordered[:early_count]
    cutoff = max(sequence.last for sequence in early)
    later = [sequence for sequence in ordered[early_count:] if sequence.first > cutoff]
    return early, later, cutoff


def fixed_count_candidates(by_split_and_camera):
    later_minimums = (OTHER_LATER_MINIMUM, MIN_LATER_SERIES)
    summary = {split: {'eligible_by_minimum': dict.fromkeys(later_minimums, 0), 'cameras': []}
               for split in NEW_CAMERA_SPLITS}
    for (split, camera), sequences in sorted(by_split_and_camera.items()):
        early, late, cutoff = fixed_count_partition(sequences, MIN_EARLY_SERIES)
        later = len(late)
        excluded = len(sequences) - len(early) - later
        group = summary[split]
        for minimum in later_minimums:
            group['eligible_by_minimum'][minimum] += later >= minimum
        group['cameras'].append({'camera': camera, 'early_series': len(early),
                                 'early_last_frame': cutoff.isoformat(), 'later_series': later,
                                 'excluded_at_boundary': excluded})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    with args.archive.open('rb') as archive:
        sha256 = hashlib.file_digest(archive, 'sha256').hexdigest()
    images, tables = read_archive(args.archive)
    categories = list(csv.DictReader(io.StringIO(tables['categories.csv'], newline='')))
    category_ids = {row['y'] for row in categories if row['y']}
    report, series = audit_metadata(images, tables['metadata.csv'], category_ids)
    by_camera = new_camera_series(series)
    sensitivity = {}
    for window in OTHER_EARLY_WINDOWS:
        by_split = chronological_candidates(by_camera, window)
        sensitivity[window] = {split: group['eligible'] for split, group in by_split.items()}
    report.update({
        'archive_sha256': sha256,
        'archive_images': len(images),
        'total_series': len(series),
        'series_by_split': dict(sorted(Counter(item.split for item in series.values()).items())),
        'categories': len(categories),
        'empty_category_rows': [row for row in categories if 'empty' in row.values()],
        'camera_selection': {
            'early_days': EARLY_DAYS,
            'min_early_series': MIN_EARLY_SERIES,
            'min_later_series': MIN_LATER_SERIES,
            'label_free_candidates': chronological_candidates(by_camera, EARLY_DAYS),
            'eligible_by_alternative_window_days': sensitivity,
        },
        'fixed_early_series_selection': {
            'requested_early_series': MIN_EARLY_SERIES,
            'later_series_minimums': [OTHER_LATER_MINIMUM, MIN_LATER_SERIES],
            'label_free_candidates': fixed_count_candidates(by_camera),
        },
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='\n') as output:
        output.write(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
