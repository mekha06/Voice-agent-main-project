import csv
import tempfile
import unittest
from pathlib import Path

from evaluation.evaluator import (EvaluationInputError, PredictionFailureError,
                                  evaluate_csv, evaluate_records)


class EvaluatorTests(unittest.TestCase):
    def test_id_matching_and_corpus_weighting(self):
        refs = [{"audio_id": "long", "dataset_name": "custom", "transcript": "a b c d e f g h i"},
                {"audio_id": "short", "dataset_name": "custom", "transcript": "x"}]
        hyps = [{"audio_id": "short", "prediction_status": "success", "prediction": "y"},
                {"audio_id": "long", "prediction_status": "success", "prediction": "a b c d e f g h i"}]
        result = evaluate_records(refs, hyps)
        self.assertEqual(result["summary"]["raw"]["wer"]["wer"], 0.1)
        self.assertEqual([clip["audio_id"] for clip in result["per_clip"]], ["long", "short"])

    def test_duplicate_unmatched_and_missing_ids_rejected(self):
        ref = [{"audio_id": "x", "transcript": "hello"}]
        with self.assertRaisesRegex(EvaluationInputError, "duplicate"):
            evaluate_records(ref + ref, [{"audio_id": "x", "prediction": "hello"}])
        with self.assertRaisesRegex(EvaluationInputError, "missing=.*x"):
            evaluate_records(ref, [])
        with self.assertRaisesRegex(EvaluationInputError, "unmatched=.*y"):
            evaluate_records(ref, [{"audio_id": "y", "prediction": "hello"}])

    def test_failed_request_is_not_a_valid_empty_prediction(self):
        ref = [{"audio_id": "x", "transcript": "hello"}]
        with self.assertRaises(PredictionFailureError):
            evaluate_records(ref, [{"audio_id": "x", "prediction_status": "failed", "prediction": ""}])
        result = evaluate_records(ref, [{"audio_id": "x", "prediction_status": "success", "prediction": ""}])
        self.assertEqual(result["per_clip"][0]["metrics"]["raw"]["wer"]["deletions"], 1)

    def test_empty_prediction_requires_explicit_success_status(self):
        with self.assertRaisesRegex(EvaluationInputError, "requires an explicit successful"):
            evaluate_records([{"audio_id": "x", "transcript": "hello"}],
                             [{"audio_id": "x", "prediction": ""}])

    def test_punctuation_only_normalized_reference_is_undefined(self):
        result = evaluate_records([{"audio_id": "x", "transcript": "..."}],
                                  [{"audio_id": "x", "prediction_status": "success", "prediction": "!!!"}])
        clip = result["per_clip"][0]
        self.assertEqual(clip["reference_transcript"], "...")
        self.assertEqual(clip["predicted_transcript"], "!!!")
        self.assertIsNone(clip["metrics"]["normalized"]["wer"]["wer"])
        self.assertEqual(clip["metrics"]["normalized"]["wer"]["undefined_reason"], "empty_reference")

    def test_empty_reference_is_undefined_and_empty_hypothesis_is_valid(self):
        result = evaluate_records([{"audio_id": "x", "transcript": ""}],
                                  [{"audio_id": "x", "prediction_status": "success", "prediction": ""}])
        self.assertIsNone(result["summary"]["raw"]["wer"]["wer"])
        self.assertEqual(result["summary"]["raw"]["wer"]["undefined_reason"], "empty_corpus_reference")

    def test_missing_prediction_value_is_not_silently_treated_as_empty(self):
        with self.assertRaisesRegex(EvaluationInputError, "missing prediction text"):
            evaluate_records([{"audio_id": "x", "transcript": "hello"}], [{"audio_id": "x"}])

    def test_mixed_dataset_rows_must_be_evaluated_separately(self):
        refs = [{"audio_id": "a", "dataset_name": "custom", "transcript": "hello"},
                {"audio_id": "b", "dataset_name": "openslr", "transcript": "ഹലോ"}]
        hyps = [{"audio_id": "a", "prediction": "hello"}, {"audio_id": "b", "prediction": "ഹലോ"}]
        with self.assertRaisesRegex(EvaluationInputError, "separately"):
            evaluate_records(refs, hyps)

    def test_csv_batch_uses_audio_ids_not_row_positions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "refs.csv").write_text("audio_id,transcript\na,one\nb,two\n", encoding="utf-8")
            (root / "preds.csv").write_text("audio_id,prediction_status,prediction\nb,success,two\na,success,one\n", encoding="utf-8")
            result = evaluate_csv(root / "refs.csv", root / "preds.csv", dataset_name="test")
            self.assertEqual(result["summary"]["raw"]["wer"]["wer"], 0)

