import unittest
from agent.evaluation import score, normalize
from evaluation.normalization import BasicNormalizer, NormalizerConfig


class Malayalam(unittest.TestCase):
    def compare(self, a, b):
        return score([dict(audio_id="x", transcript=a)], {"x": b})["details"][0]

    def test_equivalents(self):
        for a, b in [("appointment", "അപ്പോയിന്റ്മെന്റ്"), ("എനിക്ക് ഒരു", "എനിക്കൊരു"),
                     ("10 മണിക്ക്", "പത്ത് മണിക്ക്"), ("൧൦", "10"), ("ന്\u200d", "ൻ")]:
            with self.subTest(a=a):
                d = self.compare(a, b)
                self.assertGreater(d["raw_wer"], 0)
                for metric in ("norm_wer", "norm_cer", "norm_ger"):
                    self.assertEqual(d[metric], 0)
                self.assertFalse(d["digit_review"])

    def test_time(self):
        for a,b in [("10","11"), ("പത്ത്", "പതിനൊന്ന്"), ("10:15","10:50"), ("1.5","15")]:
            d = self.compare(a,b)
            self.assertTrue(d["digit_review"])
            self.assertGreater(d["relaxed_wer"], 0)

    def test_colloquial(self):
        d = self.compare("കിട്ടോ", "കിട്ടുമോ")
        self.assertEqual(d["norm_wer"], 1)
        self.assertEqual(d["relaxed_wer"], 0)
        self.assertNotEqual(normalize("വേണം"), normalize("വേണ്ട"))

    def test_grapheme(self):
        d = self.compare("കി", "ക")
        self.assertEqual(d["raw_cer"], 0.5)
        self.assertEqual(d["raw_ger"], 1)


class BasicNormalizerTests(unittest.TestCase):
    def test_case_edge_punctuation_whitespace_and_nfc(self):
        normalizer = BasicNormalizer()
        self.assertEqual(normalizer.normalize("  Appointment   വേണം.  "), "appointment വേണം")
        self.assertEqual(normalizer.normalize("é"), normalizer.normalize("e\u0301"))

    def test_numbers_joiners_and_interior_punctuation_are_preserved(self):
        normalizer = BasicNormalizer()
        self.assertEqual(normalizer.normalize("10:15 1,000 .5 1.5"), "10:15 1,000 .5 1.5")
        self.assertEqual(normalizer.normalize("ന്\u200d"), "ന്\u200d")

    def test_punctuation_policy_is_configurable(self):
        preserve = BasicNormalizer(NormalizerConfig(punctuation_policy="preserve"))
        remove = BasicNormalizer(NormalizerConfig(punctuation_policy="remove"))
        self.assertEqual(preserve.normalize("Hello!"), "hello!")
        self.assertEqual(remove.normalize("Hello! 10.5 10."), "hello 10.5 10.")

    def test_empty_punctuation_only_normalizes_to_empty(self):
        self.assertEqual(BasicNormalizer().normalize("..."), "")
