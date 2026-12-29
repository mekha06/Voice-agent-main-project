import unittest

from evaluation.metrics.ger import compute_ger, grapheme_clusters


class GERTests(unittest.TestCase):
    def test_malayalam_vowel_sign_is_in_grapheme_cluster(self):
        self.assertEqual(len(grapheme_clusters("കി")), 1)
        ger = compute_ger("കി", "ക")
        self.assertEqual(ger["reference_count"], 1)
        self.assertEqual(ger["substitutions"], 1)
        self.assertEqual(ger["ger"], 1)

    def test_unicode_combining_forms_are_clusters_but_not_equivalences(self):
        decomposed = "e\u0301"
        self.assertEqual(len(grapheme_clusters(decomposed)), 1)
        self.assertEqual(compute_ger("é", decomposed)["ger"], 1)

    def test_whitespace_policy_is_configurable(self):
        self.assertEqual(compute_ger("a b", "ab")["ger"], 1 / 3)
        self.assertEqual(compute_ger("a b", "ab", "remove")["ger"], 0)

