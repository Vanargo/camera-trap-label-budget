"""Run the registered label-budget comparison on development cameras."""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import random
import tarfile
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from statistics import mean

import numpy as np
import PIL
import scipy
import sklearn
import threadpoolctl
import torch
import torchvision
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

from audit_iwildcam import fixed_count_partition, read_archive


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / 'research' / 'pilot_v01.json'
NEGATIVE_NAMES = {'empty', 'human', 'homo sapiens', 'person', 'people', 'vehicle', 'car'}


@dataclass(frozen=True)
class Capture:
    series_id: str
    frames: tuple

    @property
    def first(self):
        return self.frames[0][0]

    @property
    def last(self):
        return self.frames[-1][0]

    @property
    def label(self):
        return int(any(animal for _, _, animal in self.frames))


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read_pilot_captures(tables):
    categories = csv.DictReader(io.StringIO(tables['categories.csv'], newline=''))
    names = {row['y']: row['name'].strip().casefold() for row in categories if row['y']}
    negative_labels = {label for label, name in names.items() if name in NEGATIVE_NAMES}
    if names.get('0') != 'empty':
        raise ValueError('The archive no longer identifies label 0 as empty')

    groups = defaultdict(list)
    used_negative = set()
    metadata = csv.DictReader(io.StringIO(tables['metadata.csv'], newline=''))
    for row in metadata:
        split = row['split']
        if split not in ('train', 'val'):
            continue
        label = row['y']
        animal = names[label] not in NEGATIVE_NAMES
        if label in negative_labels:
            used_negative.add(names[label])
        timestamp = datetime.strptime(row['datetime'], '%Y-%m-%d %H:%M:%S.%f')
        key = split, row['location_remapped'], row['sequence_remapped']
        groups[key].append((timestamp, row['filename'], animal))

    cameras = {'train': defaultdict(list), 'val': defaultdict(list)}
    for (split, camera, series_id), frames in groups.items():
        cameras[split][camera].append(Capture(series_id, tuple(sorted(frames))))
    if cameras['train'].keys() & cameras['val'].keys():
        raise ValueError('Training and development cameras overlap')
    return cameras, sorted(used_negative)


def choose_inputs(cameras, protocol):
    source = []
    for camera in sorted(cameras['train']):
        groups = defaultdict(list)
        for series in cameras['train'][camera]:
            groups[series.label].append(series)
        for label in sorted(groups):
            ordered = sorted(groups[label], key=lambda series: hashlib.sha256(series.series_id.encode()).digest())
            source.extend(ordered[:protocol['source_series_per_class_per_camera']])

    development = {}
    early_count = protocol['candidate_series_per_camera']
    for camera, series in sorted(cameras['val'].items()):
        early, later, _ = fixed_count_partition(series, early_count)
        if len(early) == early_count and len(later) >= protocol['minimum_later_series']:
            development[camera] = (early, later)

    if len(development) != protocol['development_cameras']:
        raise ValueError(f'Found {len(development)} development cameras; the protocol expects {protocol["development_cameras"]}')
    return source, development


def selected_frames(series, limit):
    frames = series.frames
    if len(frames) <= limit:
        return [filename for _, filename, _ in frames]
    return [frames[round(i * (len(frames) - 1) / (limit - 1))][1] for i in range(limit)]


def build_encoder(weights):
    model = mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.classifier = torch.nn.Identity()
    return model.eval()


def extract_features(path, weights, captures, protocol):
    model = build_encoder(weights)
    size = protocol['image_size']
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    frames_by_series = {series.series_id: selected_frames(series, protocol['max_frames_per_series'])
                        for series in captures}
    filenames = {filename for frames in frames_by_series.values() for filename in frames}
    if len(frames_by_series) != len(captures) or len(filenames) != sum(map(len, frames_by_series.values())):
        raise ValueError('Overlapping series or frames in the pilot inputs')

    print(f'Extracting features from {len(filenames):,} frames in {len(captures):,} series', flush=True)
    vectors = {}
    names, batch = [], []
    with torch.inference_mode(), tarfile.open(path, 'r|gz', bufsize=1024 * 1024) as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.parent != PurePosixPath('train') or name.name not in filenames:
                continue
            with archive.extractfile(member) as file:
                with Image.open(io.BytesIO(file.read())) as image:
                    batch.append(transform(image.convert('RGB')))
            names.append(name.name)
            if len(batch) == 64:
                vectors.update(zip(names, model(torch.stack(batch)).numpy(), strict=True))
                names.clear()
                batch.clear()
                if len(vectors) % 512 == 0:
                    print(f'Encoded {len(vectors):,} / {len(filenames):,} frames', flush=True)
            if len(vectors) + len(batch) == len(filenames):
                break
        if batch:
            vectors.update(zip(names, model(torch.stack(batch)).numpy(), strict=True))
    if vectors.keys() != filenames:
        raise ValueError(f'Missing features for {len(filenames - vectors.keys())} required frames')
    series_vectors = {series_id: np.mean([vectors[name] for name in frames], axis=0)
                      for series_id, frames in frames_by_series.items()}
    return series_vectors, len(filenames)


def fit_head(features, labels, weights=None):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        return LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000).fit(features, labels, sample_weight=weights)


def rank(scores, series_ids, *, uncertainty=False):
    if len(scores) != len(series_ids) or not np.isfinite(scores).all():
        raise ValueError('Scores must be finite and match the number of series')
    priorities = abs(np.asarray(scores) - 0.5) if uncertainty else -np.asarray(scores)
    return sorted(range(len(scores)), key=lambda index: (priorities[index], series_ids[index]))


def measure_misses(probabilities, series_ids, truth, fraction):
    quota = math.floor(len(truth) * fraction)
    kept = rank(probabilities, series_ids)[:quota]
    positives = int(truth.sum())
    missed = positives - int(truth[kept].sum())
    return {'reviewed': quota, 'positives': positives, 'missed': missed,
            'miss_rate': missed / positives if positives else None}


def adaptation_result(selected, train_x, train_y, early, early_x, later, later_x, protocol):
    share = protocol['target_fit_weight_share']
    selected_weight = len(train_y) * share / ((1 - share) * len(selected))
    weights = np.concatenate((np.ones(len(train_y)), np.full(len(selected), selected_weight)))
    labels = [early[index].label for index in selected]
    model = fit_head(np.concatenate((train_x, early_x[selected])), np.concatenate((train_y, labels)), weights)
    result = measure_misses(model.predict_proba(later_x)[:, 1], [series.series_id for series in later],
                            np.array([series.label for series in later]), protocol['review_fraction'])
    return result | {'selected_series': [early[index].series_id for index in selected]}


def compare(source, development, vectors, protocol):
    def matrix(captures):
        return np.asarray([vectors[series.series_id] for series in captures], dtype=np.float64)

    train_x = matrix(source)
    train_y = np.array([series.label for series in source])
    scaler = StandardScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    base = fit_head(train_x, train_y)
    budget = protocol['annotation_budget']
    results = []
    for camera, (early, later) in development.items():
        early_x = scaler.transform(matrix(early))
        later_x = scaler.transform(matrix(later))
        early_ids = [series.series_id for series in early]
        later_ids = [series.series_id for series in later]
        selected = rank(base.predict_proba(early_x)[:, 1], early_ids, uncertainty=True)[:budget]
        uncertain = adaptation_result(selected, train_x, train_y, early, early_x, later, later_x, protocol)
        random_runs = []
        for seed in protocol['random_seeds']:
            selected = random.Random(f'{seed}:{camera}').sample(range(len(early)), budget)
            outcome = adaptation_result(selected, train_x, train_y, early, early_x, later, later_x, protocol)
            random_runs.append(outcome | {'seed': seed})
        baseline = measure_misses(base.predict_proba(later_x)[:, 1], later_ids,
                                  np.array([series.label for series in later]), protocol['review_fraction'])
        random_average = mean(run['miss_rate'] for run in random_runs) if baseline['positives'] else None
        delta = uncertain['miss_rate'] - random_average if baseline['positives'] else None
        results.append({'camera': camera, 'early_series': early_ids, 'later_series': len(later),
                        'no_adaptation': baseline, 'uncertainty': uncertain, 'random_runs': random_runs,
                        'random_mean_miss_rate': random_average, 'paired_miss_rate_difference': delta})
        print(f'Evaluated {len(results)} / {len(development)} development cameras', flush=True)
    return results


def summarize(results):
    defined = [row for row in results if row['paired_miss_rate_difference'] is not None]
    return {'cameras': len(results), 'cameras_with_positive_later_series': len(defined),
            'mean_paired_miss_rate_difference': mean(row['paired_miss_rate_difference'] for row in defined) if defined else None,
            'mean_uncertainty_miss_rate': mean(row['uncertainty']['miss_rate'] for row in defined) if defined else None,
            'mean_random_miss_rate': mean(row['random_mean_miss_rate'] for row in defined) if defined else None,
            'mean_no_adaptation_miss_rate': mean(row['no_adaptation']['miss_rate'] for row in defined) if defined else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a fresh path')

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding='utf-8'))
    archive_hash = sha256(args.archive)
    weights_hash = sha256(args.weights)
    if archive_hash != protocol['archive_sha256']:
        parser.error('Archive SHA-256 does not match the protocol')
    if weights_hash != protocol['encoder_weights_sha256']:
        parser.error(f'Weights SHA-256 does not match {protocol["encoder_weights"]}')

    print('Reading the verified archive index', flush=True)
    _, tables = read_archive(args.archive)
    cameras, negative_names = read_pilot_captures(tables)
    source, development = choose_inputs(cameras, protocol)
    captures = source + [series for early, later in development.values() for series in (*early, *later)]
    torch.set_num_threads(4)
    vectors, frame_count = extract_features(args.archive, args.weights, captures, protocol)
    with threadpool_limits(limits=1):
        results = compare(source, development, vectors, protocol)

    report = {'protocol': protocol, 'protocol_sha256': sha256(PROTOCOL_PATH),
              'code_sha256': {'pilot': sha256(Path(__file__)),
                              'data_audit': sha256(Path(__file__).with_name('audit_iwildcam.py'))},
              'archive_sha256': archive_hash, 'weights_sha256': weights_hash,
              'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                              'torch': torch.__version__, 'torchvision': torchvision.__version__,
                              'numpy': np.__version__, 'pillow': PIL.__version__, 'scikit-learn': sklearn.__version__,
                              'scipy': scipy.__version__, 'threadpoolctl': threadpoolctl.__version__,
                              'device': 'cpu', 'torch_threads': torch.get_num_threads()},
              'data_used': {'source_split': 'train', 'development_split': 'val',
                            'source_series': len(source), 'encoded_frames': frame_count,
                            'negative_categories_seen': negative_names},
              'summary': summarize(results), 'cameras': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='\n') as file:
        file.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
