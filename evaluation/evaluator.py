from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .metrics import compute_cer, compute_ger, compute_wer
from .normalization import BasicNormalizer, NormalizerConfig

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "evaluation.yaml"
FAILURE_STATUSES = {"failed", "failure", "error", "timeout", "cancelled", "canceled"}
SUCCESS_STATUSES = {"success", "ok", "completed", "empty"}


class EvaluationInputError(ValueError):
    """Raised when references or predictions cannot be matched safely."""


class PredictionFailureError(EvaluationInputError):
    """Raised when a model request failed rather than returning a transcript."""


@dataclass(frozen=True)
class EvaluationConfig:
    metric_version: str = "2a.1"
    raw_whitespace_policy: str = "preserve"
    normalized_whitespace_policy: str = "collapse"
    unicode_form: str = "NFC"
    casefold: bool = True
    punctuation_policy: str = "strip_edge"
    empty_reference_policy: str = "undefined"
    tokenization_policy: str = "unicode_whitespace_split"
    dataset_grouping_policy: str = "separate"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "EvaluationConfig":
        normal = value.get("normalization", {})
        metrics = value.get("metrics", {})
        data = value.get("dataset_grouping", {})
        config = cls(metric_version=str(value.get("metric_version", "2a.1")),
                     raw_whitespace_policy=str(metrics.get("raw_whitespace_policy", "preserve")),
                     normalized_whitespace_policy=str(normal.get("whitespace_policy", "collapse")),
                     unicode_form=str(normal.get("unicode_form", "NFC")),
                     casefold=bool(normal.get("casefold", True)),
                     punctuation_policy=str(normal.get("punctuation_policy", "strip_edge")),
                     empty_reference_policy=str(value.get("empty_reference_policy", "undefined")),
                     tokenization_policy=str(metrics.get("tokenization_policy", "unicode_whitespace_split")),
                     dataset_grouping_policy=str(data.get("policy", "separate")))
        if config.raw_whitespace_policy not in ("preserve", "collapse", "remove"):
            raise ValueError("invalid raw_whitespace_policy")
        if config.normalized_whitespace_policy not in ("preserve", "collapse", "remove"):
            raise ValueError("invalid normalized whitespace_policy")
        if config.dataset_grouping_policy != "separate":
            raise ValueError("Phase 2A supports separate dataset evaluation only")
        if config.empty_reference_policy != "undefined":
            raise ValueError("Phase 2A empty-reference policy must be undefined")
        return config

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> "EvaluationConfig":
        with path.open("r", encoding="utf-8") as stream:
            value = yaml.safe_load(stream) or {}
        return cls.from_mapping(value)

    def normalizer(self) -> BasicNormalizer:
        return BasicNormalizer(NormalizerConfig(unicode_form=self.unicode_form, casefold=self.casefold,
                                                whitespace_policy=self.normalized_whitespace_policy,
                                                punctuation_policy=self.punctuation_policy))


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _pick(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return None


def _unique_id_map(rows: Sequence[Mapping[str, Any]], side: str) -> dict[str, Mapping[str, Any]]:
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        audio_id = row.get("audio_id")
        if _is_missing(audio_id) or not isinstance(audio_id, str) or not audio_id:
            raise EvaluationInputError(f"{side} contains a missing or invalid audio_id")
        if audio_id in output:
            raise EvaluationInputError(f"{side} contains duplicate audio_id: {audio_id}")
        output[audio_id] = row
    return output


def _metric_result(kind: str, reference: str, hypothesis: str, whitespace: str) -> dict[str, Any]:
    if kind == "wer":
        return compute_wer(reference, hypothesis)
    if kind == "cer":
        return compute_cer(reference, hypothesis, whitespace)  # type: ignore[arg-type]
    return compute_ger(reference, hypothesis, whitespace)  # type: ignore[arg-type]


def _corpus_metric(clip_metrics: Sequence[Mapping[str, Any]], kind: str) -> dict[str, Any]:
    count_fields = ("reference_count", "hypothesis_count", "correct_units", "substitutions", "deletions", "insertions")
    totals = {key: sum(int(item[key]) for item in clip_metrics) for key in count_fields}
    ref_count = totals["reference_count"]
    errors = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    rate = errors / ref_count if ref_count else None
    percentage = rate * 100.0 if rate is not None else None
    labels = {"wer": "word", "cer": "character", "ger": "grapheme"}
    result = {**totals, "total_errors": errors, "rate": rate, "percentage": percentage,
              "defined": bool(ref_count), "undefined_reason": None if ref_count else "empty_corpus_reference",
              kind: rate, f"{kind}_percent": percentage}
    result[f"reference_{labels[kind]}_count"] = ref_count
    result[f"hypothesis_{labels[kind]}_count"] = totals["hypothesis_count"]
    result[f"correct_{labels[kind]}s"] = totals["correct_units"]
    return result


def evaluate_records(references: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]], *,
                     dataset_name: str | None = None,
                     config: EvaluationConfig | None = None) -> dict[str, Any]:
    """Evaluate one dataset. Prediction/reference matching always uses audio_id."""
    cfg = config or EvaluationConfig.load()
    refs = _unique_id_map(references, "references")
    hyps = _unique_id_map(predictions, "predictions")
    ref_datasets = {str(row["dataset_name"]) for row in references
                    if not _is_missing(row.get("dataset_name")) and str(row.get("dataset_name"))}
    if len(ref_datasets) > 1:
        raise EvaluationInputError("Evaluate each dataset separately; mixed dataset rows are not aggregated")
    inferred = next(iter(ref_datasets), None)
    if dataset_name and inferred and dataset_name != inferred:
        raise EvaluationInputError(f"dataset_name {dataset_name!r} does not match reference rows {inferred!r}")
    resolved_dataset = dataset_name or inferred or "unspecified"
    if refs.keys() != hyps.keys():
        missing = sorted(refs.keys() - hyps.keys())
        extra = sorted(hyps.keys() - refs.keys())
        raise EvaluationInputError(f"prediction IDs do not match references; missing={missing}, unmatched={extra}")

    normalizer = cfg.normalizer()
    per_clip: list[dict[str, Any]] = []
    for audio_id, ref_row in refs.items():
        hyp_row = hyps[audio_id]
        pred_dataset = hyp_row.get("dataset_name")
        if pred_dataset and str(pred_dataset) != resolved_dataset:
            raise EvaluationInputError(f"prediction dataset mismatch for {audio_id}: {pred_dataset}")
        status_value = hyp_row.get("prediction_status", hyp_row.get("status"))
        status = str(status_value).strip().casefold() if not _is_missing(status_value) else ""
        if status in FAILURE_STATUSES:
            raise PredictionFailureError(f"prediction failed for {audio_id}: status={status}")
        if status and status not in SUCCESS_STATUSES:
            raise EvaluationInputError(f"unknown prediction status for {audio_id}: {status}")
        reference = _pick(ref_row, "reference_transcript", "transcript")
        prediction = _pick(hyp_row, "predicted_transcript", "prediction", "transcript")
        if _is_missing(reference) or not isinstance(reference, str):
            raise EvaluationInputError(f"missing reference transcript for {audio_id}")
        if _is_missing(prediction) or not isinstance(prediction, str):
            raise EvaluationInputError(f"missing prediction text for {audio_id}; use an empty string for valid empty output")
        if prediction == "" and status not in SUCCESS_STATUSES:
            raise EvaluationInputError(f"empty prediction for {audio_id} requires an explicit successful prediction_status")
        normalized_reference = normalizer.normalize(reference)
        normalized_prediction = normalizer.normalize(prediction)
        raw = {kind: _metric_result(kind, reference, prediction, cfg.raw_whitespace_policy)
               for kind in ("wer", "cer", "ger")}
        normalized = {kind: _metric_result(kind, normalized_reference, normalized_prediction,
                                           cfg.normalized_whitespace_policy)
                      for kind in ("wer", "cer", "ger")}
        per_clip.append({"audio_id": audio_id, "dataset_name": resolved_dataset,
                         "reference_transcript": reference, "predicted_transcript": prediction,
                         "normalized_reference": normalized_reference,
                         "normalized_prediction": normalized_prediction,
                         "prediction_status": status or "unspecified_success",
                         "metadata": ref_row.get("metadata", {}),
                         "metrics": {"raw": raw, "normalized": normalized}})
    summary: dict[str, Any] = {"clips": len(per_clip), "raw": {}, "normalized": {}}
    for mode in ("raw", "normalized"):
        for kind in ("wer", "cer", "ger"):
            summary[mode][kind] = _corpus_metric([clip["metrics"][mode][kind] for clip in per_clip], kind)
    return {"metric_version": cfg.metric_version, "dataset_name": resolved_dataset,
            "config": {"unicode_form": cfg.unicode_form, "casefold": cfg.casefold,
                       "raw_whitespace_policy": cfg.raw_whitespace_policy,
                       "normalized_whitespace_policy": cfg.normalized_whitespace_policy,
                       "punctuation_policy": cfg.punctuation_policy,
                       "tokenization_policy": cfg.tokenization_policy},
            "summary": summary, "per_clip": per_clip}


def evaluate_batch(references: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]], *,
                   dataset_name: str | None = None,
                   config: EvaluationConfig | None = None) -> dict[str, Any]:
    """Backward-friendly alias for batch evaluation from in-memory rows."""
    return evaluate_records(references, predictions, dataset_name=dataset_name, config=config)


def evaluate_csv(reference_csv: Path, prediction_csv: Path, *, dataset_name: str | None = None,
                 config: EvaluationConfig | None = None) -> dict[str, Any]:
    def load(path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if not reader.fieldnames or "audio_id" not in reader.fieldnames:
                raise EvaluationInputError(f"{path} must contain an audio_id column")
            return list(reader)
    return evaluate_records(load(reference_csv), load(prediction_csv), dataset_name=dataset_name, config=config)
