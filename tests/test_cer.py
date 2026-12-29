import unittest

import jiwer

from evaluation.metrics.cer import compute_cer


class CERTests(unittest.TestCase):
    def test_code_point_counts_and_whitespace(self):
        self.assertEqual(compute_cer("a b", "ab")["cer"], 1 / 3)
        self.assertEqual(compute_cer("a  b", "a b", "collapse")["cer"], 0)
        self.assertEqual(compute_cer("a b", "ab", "remove")["cer"], 0)

    def test_combining_mark_is_a_code_point(self):
        result = compute_cer("കി", "ക")
        self.assertEqual(result["reference_count"], 2)
        self.assertEqual(result["deletions"], 1)
        self.assertEqual(result["cer"], 0.5)

    def test_punctuation_and_joiner_are_counted(self):
        self.assertEqual(compute_cer("a.", "a")["deletions"], 1)
        result = compute_cer("ൻ", "ന്\u200d")
        self.assertEqual((result["reference_count"], result["hypothesis_count"], result["cer"]), (1, 3, 3.0))

    def test_cross_check_with_jiwer_same_code_point_policy(self):
        reference, hypothesis = "എനിക്ക് appointment വേണം", "എനിക്ക് doctor വേണം"
        transform = jiwer.Compose([jiwer.ReduceToSingleSentence(), jiwer.ReduceToListOfListOfChars()])
        checked = jiwer.process_characters(reference, hypothesis,
                                           reference_transform=transform,
                                           hypothesis_transform=transform)
        actual = compute_cer(reference, hypothesis)
        self.assertAlmostEqual(actual["cer"], checked.cer)
        self.assertEqual((actual["substitutions"], actual["insertions"], actual["deletions"]),
                         (checked.substitutions, checked.insertions, checked.deletions))

