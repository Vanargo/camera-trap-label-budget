import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from run_held_out_evaluation import read_reserved_cameras, score_rankings, summarize, summarize_ranking


class HeldOutEvaluationTest(unittest.TestCase):
    def test_ranking_score_detects_a_change_outside_primary_review(self):
        series = ['a', 'b', 'c', 'd']
        labels = np.array([1, 0, 0, 1])
        better = score_rankings([0.9, 0.7, 0.6, 0.8], series, labels)
        worse = score_rankings([0.9, 0.8, 0.7, 0.6], series, labels)

        self.assertEqual(better['outcomes']['25'], worse['outcomes']['25'])
        self.assertEqual(better['average_precision'], 1.0)
        self.assertEqual(worse['average_precision'], 0.75)
        self.assertEqual(score_rankings([0.5] * 4, series, labels)['average_precision'], 0.5)

    def test_single_class_cameras_have_explicit_metric_boundaries(self):
        series = ['a', 'b', 'c', 'd']
        scores = [0.9, 0.7, 0.6, 0.8]
        positive = score_rankings(scores, series, np.ones(4, dtype=int))
        empty = score_rankings(scores, series, np.zeros(4, dtype=int))
        rows = [{'uncertainty': run, 'random_runs': [run], 'no_adaptation': run} for run in (positive, empty)]

        self.assertIsNone(positive['average_precision'])
        self.assertEqual(positive['outcomes']['25']['minimum_misses'], 3)
        self.assertIsNone(empty['outcomes']['25']['miss_rate'])
        self.assertEqual(summarize(rows, 25)['cameras_with_positive_later_series'], 1)
        self.assertEqual(summarize(rows, 25)['reviewed_series_total'], 2)
        self.assertEqual(summarize_ranking(rows)['cameras_with_both_labels'], 0)

    def test_final_parser_uses_only_the_official_test_split(self):
        reserved = read_reserved_cameras({
            'categories.csv': 'y,name\n0,empty\n2,animal\n',
            'metadata.csv': (
                'split,location_remapped,sequence_remapped,filename,datetime,y\n'
                'val,c1,s1,photo1.jpg,invalid datetime,unknown label\n'
                'test,c2,s2,photo2.jpg,2020-01-01 01:00:00.000,2\n'
                'id_test,c3,s3,photo3.jpg,invalid datetime,unknown label\n'
            ),
        })

        self.assertEqual(set(reserved), {'c2'})
        self.assertEqual(reserved['c2'][0].label, 1)
