"""Draw per-camera differences in missed animal series at 25% review."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def camera_differences(report):
    primary = str(report['primary_review_percent'])
    differences = []
    for row in report['cameras']:
        uncertainty = row['uncertainty']['outcomes'][primary]
        if not uncertainty['positives']:
            continue
        random = [run['outcomes'][primary]['missed'] for run in row['random_runs']]
        difference = Fraction(100 * (uncertainty['missed'] * len(random) - sum(random)),
                              uncertainty['positives'] * len(random))
        differences.append((row['camera'], difference))
    return sorted(differences, key=lambda row: (row[1], int(row[0])))


def draw(report, output):
    differences = camera_differences(report)
    camera_ids, delta = zip(*differences, strict=True)
    blue, orange, gray = '#166c84', '#aa4a28', '#8a97a4'
    colors = [blue if value < 0 else orange if value > 0 else gray for value in delta]
    y = list(range(len(camera_ids)))
    values = list(map(float, delta))

    fig, axis = plt.subplots(figsize=(8, 5.2))
    fig.subplots_adjust(left=0.15, right=0.96, top=0.81, bottom=0.16)
    fig.text(0.15, 0.94, 'Which sampling approach missed fewer sequences?',
             fontsize=14, fontweight='bold', color='#192d40')
    fig.text(0.15, 0.888, f'{len(differences)} held-out cameras | Review budget: {report["primary_review_percent"]}% of later sequences',
             fontsize=9, color='#465a6d')
    axis.set_axisbelow(True)
    axis.grid(axis='x', color='#e5ebf0', linewidth=0.8)
    axis.axvline(0, color='#8a97a4', linewidth=1)
    axis.hlines(y, 0, values, colors=colors, linewidth=1.6)
    axis.scatter(values, y, color=colors, s=22, zorder=3)
    axis.set_yticks(y, camera_ids)
    axis.invert_yaxis()
    axis.set_xlim(min(values) - 1.5, max(values) + 1.3)
    axis.set_ylabel('Camera ID', fontsize=9)
    axis.set_xlabel('Miss rate: uncertainty minus random (percentage points)', fontsize=9)
    axis.tick_params(length=0, labelsize=8, pad=5)
    for spine in axis.spines.values():
        spine.set_visible(False)

    for i, value in enumerate(values):
        if value:
            axis.annotate(f'{value:+.2f}', (value, i), xytext=(6 if value > 0 else -6, 0),
                          textcoords='offset points', ha='left' if value > 0 else 'right', va='center',
                          color=colors[i], fontsize=8)

    n_lower = sum(value < 0 for value in delta)
    n_tied = sum(value == 0 for value in delta)
    n_higher = sum(value > 0 for value in delta)
    fig.text(0.15, 0.037, f'Uncertainty missed fewer: {n_lower}   |   Tie: {n_tied}   |   Random missed fewer: {n_higher}',
             color='#465a6d', fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text(encoding='utf-8')), args.output)


if __name__ == '__main__':
    main()
