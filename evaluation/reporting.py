from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _flatten_metrics(clip: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"audio_id": clip["audio_id"], "dataset_name": clip["dataset_name"],
                           "prediction_status": clip["prediction_status"],
                           "reference_transcript": clip["reference_transcript"],
                           "predicted_transcript": clip["predicted_transcript"],
                           "normalized_reference": clip["normalized_reference"],
                           "normalized_prediction": clip["normalized_prediction"]}
    for mode in ("raw", "normalized"):
        for metric, values in clip["metrics"][mode].items():
            for field in ("reference_count", "hypothesis_count", "correct_units", "substitutions",
                          "deletions", "insertions", "total_errors", "rate", "percentage", "defined"):
                row[f"{mode}_{metric}_{field}"] = values[field]
    return row


def write_evaluation_report(result: dict[str, Any], output_dir: Path, prefix: str = "evaluation") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_flatten_metrics(clip) for clip in result["per_clip"]]
    for row in rows:
        row["result_type"] = "synthetic_test_only" if result.get("synthetic_only") else "evaluation"
    if rows:
        with (output_dir / f"{prefix}_per_clip_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output_dir / f"{prefix}_summary.json").write_text(
        json.dumps({key: value for key, value in result.items() if key != "per_clip"}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    errors: list[dict[str, Any]] = []
    for row in rows:
        if any(row[f"{mode}_{metric}_total_errors"] for mode in ("raw", "normalized")
               for metric in ("wer", "cer", "ger")):
            errors.append({key: value for key, value in row.items() if key == "audio_id" or
                           key.endswith(("_total_errors", "_substitutions", "_deletions", "_insertions")) or
                           key in ("reference_transcript", "predicted_transcript", "normalized_reference",
                                   "normalized_prediction")})
    fields = list(errors[0]) if errors else ["audio_id"]
    with (output_dir / f"{prefix}_error_analysis.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(errors)
