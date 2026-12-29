import unittest
import jiwer

from evaluation.metrics.wer import compute_wer


class WERTests(unittest.TestCase):
    def test_controlled_code_mixed_cases(self):
        ref = "എനിക്ക് ഒരു appointment വേണം"
        self.assertEqual(compute_wer(ref, ref)["wer"], 0)
        self.assertEqual(compute_wer(ref, "എനിക്ക് ഒരു doctor വേണം")["wer"], 0.25)
        self.assertEqual(compute_wer(ref, "എനിക്ക് appointment വേണം")["wer"], 0.25)
        self.assertEqual(compute_wer(ref, "എനിക്ക് ഇന്ന് ഒരു appointment വേണം")["wer"], 0.25)
        self.assertEqual(compute_wer(ref, "എനിക്ക് ഒരു അപ്പോയിന്റ്മെന്റ് വേണം")["wer"], 0.25)

    def test_slang_and_numbers_remain_lexically_different(self):
        self.assertGreater(compute_wer("നാളെ appointment കിട്ടോ", "നാളെ appointment കിട്ടുമോ")["wer"], 0)
        result = compute_wer("നാളെ 10 മണിക്ക് appointment വേണം", "നാളെ 11 മണിക്ക് appointment വേണം")
        self.assertEqual(result["substitutions"], 1)
        self.assertGreater(result["wer"], 0)

    def test_insertions_can_exceed_one_hundred_percent(self):
        result = compute_wer("x", "a b c")
        self.assertEqual(result["total_errors"], 3)
        self.assertEqual(result["wer"], 3.0)
        self.assertEqual(result["wer_percent"], 300.0)

    def test_empty_reference_is_undefined_not_zero(self):
        result = compute_wer("", "one two")
        self.assertFalse(result["defined"])
        self.assertIsNone(result["wer"])
        self.assertEqual(result["insertions"], 2)

    def test_repeat_word_counts_as_insertion(self):
        result = compute_wer("one two", "one one two")
        self.assertEqual((result["insertions"], result["wer"]), (1, 0.5))

    def test_cross_check_with_jiwer_same_word_policy(self):
        reference, hypothesis = "a b c d", "a x c d extra"
        transform = jiwer.Compose([jiwer.ReduceToSingleSentence(), jiwer.ReduceToListOfListOfWords()])
        checked = jiwer.process_words(reference, hypothesis,
                                      reference_transform=transform,
                                      hypothesis_transform=transform)
        actual = compute_wer(reference, hypothesis)
        self.assertAlmostEqual(actual["wer"], checked.wer)
        self.assertEqual((actual["substitutions"], actual["insertions"], actual["deletions"]),
                         (checked.substitutions, checked.insertions, checked.deletions))

    def test_requested_result_fields(self):
        result = compute_wer("one two", "one three")
        self.assertEqual(result["reference_word_count"], 2)
        self.assertEqual(result["hypothesis_word_count"], 2)
        self.assertEqual(result["correct_words"], 1)
        self.assertEqual(result["substitutions"], 1)
        self.assertEqual(result["total_errors"], 1)
        self.assertEqual(result["wer_percent"], 50.0)
