from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from .evaluator import evaluate_records
from .reporting import write_evaluation_report

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "evaluation"

CASES = [
    ("SYN_001", "Exact match", "എനിക്ക് ഒരു appointment വേണം", "എനിക്ക് ഒരു appointment വേണം"),
    ("SYN_002", "One substitution", "എനിക്ക് ഒരു appointment വേണം", "എനിക്ക് ഒരു doctor വേണം"),
    ("SYN_003", "One deletion", "എനിക്ക് ഒരു appointment വേണം", "എനിക്ക് appointment വേണം"),
    ("SYN_004", "One insertion", "എനിക്ക് ഒരു appointment വേണം", "എനിക്ക് ഇന്ന് ഒരു appointment വേണം"),
    ("SYN_005", "Script variation", "എനിക്ക് ഒരു appointment വേണം", "എനിക്ക് ഒരു അപ്പോയിന്റ്മെന്റ് വേണം"),
    ("SYN_006", "Slang variation", "നാളെ appointment കിട്ടോ", "നാളെ appointment കിട്ടുമോ"),
    ("SYN_007", "Critical numerical difference", "നാളെ 10 മണിക്ക് appointment വേണം", "നാളെ 11 മണിക്ക് appointment വേണം"),
    ("SYN_008", "Case and punctuation variation", "Appointment വേണം.", "appointment വേണം"),
]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_reference_manifest() -> dict[str, Any]:
    datasets = [("custom", ROOT / "data" / "custom" / "processed_metadata.csv",
                 ROOT / "data" / "custom" / "processed_audio"),
                ("openslr_63_female", ROOT / "data" / "openslr_63" / "processed_metadata.csv",
                 ROOT / "data" / "openslr_63" / "processed_audio")]
    entries: list[dict[str, str]] = []
    for dataset_name, manifest_path, audio_root in datasets:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            audio_path = audio_root / row["processed_audio_path"]
            transcript_hash = hashlib.sha256(row["transcript"].encode("utf-8")).hexdigest()
            audio_hash = hashlib.sha256(audio_path.read_bytes()).hexdigest()
            entries.append({"dataset_name": dataset_name, "audio_id": row["audio_id"],
                            "reference_sha256": transcript_hash, "processed_audio_sha256": audio_hash})
    config_hash = hashlib.sha256((ROOT / "configs" / "evaluation.yaml").read_bytes()).hexdigest()
    return {"manifest_version": "2a.1", "evaluation_config_sha256": config_hash,
            "selection": {"custom": "all valid recordings", "openslr_seed": 42,
                          "openslr_sample_size": len([r for r in entries if r["dataset_name"] == "openslr_63_female"])},
            "contains_transcripts": False,
            "contains_private_reference_hashes": True, "recordings": entries}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    references = [{"audio_id": audio_id, "dataset_name": "synthetic", "transcript": reference}
                  for audio_id, _, reference, _ in CASES]
    predictions = [{"audio_id": audio_id, "dataset_name": "synthetic", "result_type": "synthetic_test_only",
                    "prediction_status": "success",
                    "prediction": prediction}
                   for audio_id, _, _, prediction in CASES]
    _write_csv(OUTPUT / "synthetic_predictions.csv", predictions)
    result = evaluate_records(references, predictions, dataset_name="synthetic")
    result["synthetic_only"] = True
    result["note"] = "Controlled examples; not model output and not real system performance."
    write_evaluation_report(result, OUTPUT, "synthetic")
    with (OUTPUT / "synthetic_summary.json").open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    summary["synthetic_only"] = True
    summary["note"] = "Controlled examples; not model output and not real system performance."
    (OUTPUT / "synthetic_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = build_reference_manifest()
    (OUTPUT / "evaluation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(CASES)} synthetic examples and {len(manifest['recordings'])} private reference/audio hashes to {OUTPUT}")


if __name__ == "__main__":
    main()
