import unittest

from evaluation.metrics.edit_distance import edit_counts, levenshtein_distance


class EditDistanceTests(unittest.TestCase):
    def test_known_distance(self):
        self.assertEqual(levenshtein_distance(list("kitten"), list("sitting")), 3)

    def test_edit_counts(self):
        result = edit_counts(["a", "b", "c"], ["a", "x", "c", "d"])
        self.assertEqual((result.correct_units, result.substitutions, result.deletions, result.insertions), (2, 1, 0, 1))

    def test_tie_prefers_substitution(self):
        result = edit_counts(["a"], ["b"])
        self.assertEqual((result.substitutions, result.deletions, result.insertions), (1, 0, 0))

    def test_empty_sequences_keep_insertions(self):
        result = edit_counts([], ["a", "b"])
        self.assertEqual((result.reference_count, result.insertions, result.rate), (0, 2, None))
