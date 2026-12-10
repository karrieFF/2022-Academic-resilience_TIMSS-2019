"""Regression checks for cohort membership and variable-specific missing codes."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from resilience_utils import define_resilience, label_countries, predictor_columns, recode_missing


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.students = pd.DataFrame({
            "BSBGHER": range(8), "BSSSCI01": [8, 6, 7, 5, 4, 3, 2, 1],
        }, index=range(100, 108))

    def test_top_quarter_cutoff_does_not_include_next_rank(self):
        result = define_resilience(self.students)
        self.assertEqual(result.index.tolist(), [100, 101])
        self.assertEqual(result["resilience"].tolist(), [1, 0])
        self.assertNotIn("resilience", self.students)

    def test_score_ties_at_threshold_are_resilient(self):
        self.students.loc[101, "BSSSCI01"] = 7
        self.assertEqual(define_resilience(self.students)["resilience"].tolist(), [1, 1])

    def test_numeric_strings_are_ranked_numerically(self):
        students = self.students.copy()
        students["BSSSCI01"] = ["10", "6", "9", "5", "4", "3", "2", "1"]
        self.assertEqual(define_resilience(students)["resilience"].tolist(), [1, 0])

    def test_missing_label_inputs_are_excluded_and_index_is_preserved(self):
        self.students.loc[100, "BSBGHER"] = np.nan
        self.students.loc[107, "BSSSCI01"] = np.nan
        result = define_resilience(self.students)
        self.assertEqual(result.index.tolist(), [101])
        self.assertEqual(result["resilience"].tolist(), [0])

    def test_each_country_uses_its_own_cutoffs(self):
        first = self.students.assign(IDCNTRY=344)
        second = self.students.assign(IDCNTRY=702, BSSSCI01=self.students.BSSSCI01 + 100)
        combined = pd.concat([first, second], ignore_index=True)
        result = label_countries(combined)
        self.assertEqual(result.groupby("IDCNTRY")["resilience"].apply(list).to_dict(),
                         {344: [1, 0], 702: [1, 0]})

    def test_ses_ties_keep_input_order(self):
        self.students["BSBGHER"] = 1
        self.assertEqual(define_resilience(self.students).index.tolist(), [100, 101])

    def test_invalid_shares_and_small_cohorts_raise(self):
        for share in [0, 1, -0.1, 2]:
            with self.subTest(share=share), self.assertRaises(ValueError):
                define_resilience(self.students, share=share)
        with self.assertRaises(ValueError):
            define_resilience(self.students.head(3))

    def test_duplicate_indices_raise(self):
        with self.assertRaises(ValueError):
            define_resilience(pd.concat([self.students, self.students]))


class CleaningTests(unittest.TestCase):
    def test_codes_only_apply_to_the_configured_column(self):
        original = pd.DataFrame({"scale": [9, 99, " "], "item": [9, "9", "\t"]})
        before = original.copy(deep=True)
        cleaned = recode_missing(original, {"item": [9]})
        self.assertEqual(cleaned["scale"].iloc[:2].tolist(), [9, 99])
        self.assertTrue(cleaned["item"].isna().all())
        self.assertTrue(pd.isna(cleaned["scale"].iloc[2]))
        assert_frame_equal(original, before)

    def test_outcome_cannot_enter_predictor_block(self):
        with self.assertRaises(ValueError):
            predictor_columns(pd.DataFrame(columns=["BTBS14", "BSSSCI01", "ITSEX"]))


if __name__ == "__main__":
    unittest.main()
