import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from audit_iwildcam import fixed_count_partition
    from run_label_budget_pilot import Capture, measure_misses, read_pilot_captures


class PilotContractTest(unittest.TestCase):
    def test_series_touching_the_early_period_do_not_enter_evaluation(self):
        start = datetime(2020, 1, 1)
        early = Capture('early', ((start, '1.jpg', False),
                                  (start + timedelta(seconds=2), '2.jpg', True)))
        touching = Capture('touching', ((start + timedelta(seconds=2), '3.jpg', False),))
        late = Capture('late', ((start + timedelta(seconds=3), '4.jpg', True),))

        selected, evaluated, _ = fixed_count_partition([late, touching, early], 1)

        self.assertEqual(selected, [early])
        self.assertEqual(evaluated, [late])
        self.assertEqual(early.label, 1)

    def test_development_parser_ignores_test_camera_labels(self):
        cameras, negatives = read_pilot_captures({
            'categories.csv': 'y,name\n0,empty\n1,human\n2,animal\n',
            'metadata.csv': (
                'split,location_remapped,sequence_remapped,filename,datetime,y\n'
                'train,c1,s1,photo1.jpg,2020-01-01 01:00:00.000,1\n'
                'val,c2,s2,photo2.jpg,2020-01-01 01:00:00.000,2\n'
                'test,c3,s3,photo3.jpg,invalid datetime,unknown label\n'
            ),
        })

        self.assertEqual(set(cameras), {'train', 'val'})
        self.assertEqual(cameras['train']['c1'][0].label, 0)
        self.assertEqual(cameras['val']['c2'][0].label, 1)
        self.assertEqual(negatives, ['human'])

    def test_missed_series_and_undefined_rate(self):
        result = measure_misses([0.9, 0.8, 0.7, 0.6], ['a', 'b', 'c', 'd'], np.array([0, 1, 1, 0]), 0.5)
        empty_result = measure_misses([0.9, 0.8], ['a', 'b'], np.array([0, 0]), 0.5)

        self.assertEqual(result, {'reviewed': 2, 'positives': 2, 'missed': 1, 'miss_rate': 0.5})
        self.assertIsNone(empty_result['miss_rate'])
