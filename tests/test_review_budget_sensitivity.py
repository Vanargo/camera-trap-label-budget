import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from check_review_budgets import budget_summary, select_budget, verify_review_change


def camera_result(reviewed, chosen, random_misses):
    def outcome(missed):
        return {'reviewed': reviewed, 'positives': 8, 'missed': missed, 'miss_rate': missed / 8}

    return {'camera': 'example', 'early_series': ['a', 'b'], 'later_series': 20,
            'no_adaptation': outcome(chosen), 'uncertainty': outcome(chosen) | {'selected_series': ['a']},
            'random_runs': [outcome(missed) | {'seed': i, 'selected_series': ['b']}
                            for i, missed in enumerate(random_misses)],
            'random_mean_miss_rate': sum(random_misses) / (8 * len(random_misses)),
            'paired_miss_rate_difference': (chosen - sum(random_misses) / len(random_misses)) / 8}


class ReviewBudgetSensitivityTest(unittest.TestCase):
    def test_equal_average_can_hide_different_random_repeats(self):
        summary = budget_summary([camera_result(5, 4, [3, 5])], 25)

        self.assertEqual(summary['mean_paired_miss_rate_difference'], 0)
        self.assertEqual(summary['cameras_with_any_random_difference'], 1)
        self.assertEqual(summary['cameras_all_adapted_at_minimum'], 0)
        self.assertEqual(summary['cameras_detail'][0]['minimum_misses'], 3)

    def test_expanding_review_keeps_selections_and_cannot_increase_misses(self):
        smaller = [camera_result(2, 6, [7, 6])]
        larger = [camera_result(5, 4, [6, 3])]
        verify_review_change(smaller, larger)

        changed_selection = deepcopy(larger)
        changed_selection[0]['uncertainty']['selected_series'] = ['b']
        with self.assertRaisesRegex(ValueError, 'annotation selection'):
            verify_review_change(smaller, changed_selection)

        increased_misses = deepcopy(larger)
        increased_misses[0]['random_runs'][1]['missed'] = 7
        with self.assertRaisesRegex(ValueError, 'fixed-ranking'):
            verify_review_change(smaller, increased_misses)

    def test_selection_prioritizes_differences_then_headroom_then_larger_quota(self):
        def diagnostics(differences, above_minimum):
            return {'cameras_with_any_random_difference': differences,
                    'cameras_above_minimum_in_any_adapted_run': above_minimum}

        self.assertEqual(select_budget({10: diagnostics(2, 3), 25: diagnostics(1, 4)}), 10)
        self.assertEqual(select_budget({10: diagnostics(2, 3), 25: diagnostics(2, 2)}), 10)
        self.assertEqual(select_budget({10: diagnostics(2, 3), 25: diagnostics(2, 3)}), 25)
