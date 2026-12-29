from __future__ import annotations

import argparse
import json
import logging
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.common import CUSTOM, OPENSLR, inspect_wav, read_csv, safe_audio_path, setup_logging, sha256, write_csv

REPORTS = Path("reports")
OUTPUT_FIELDS = ["dataset", "audio_id", "audio_path", "status", "errors", "warnings", "sha256",
                 "duration_sec", "actual_sample_rate", "channels", "transcript_chars", "transcript_words"]


def validate_one(name: str, manifest: Path, audio_root: Path, tsv: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = read_csv(manifest, "\t" if tsv else ",")
    report: list[dict[str, Any]] = []
    ids: Counter[str] = Counter()
    names: Counter[str] = Counter()
    transcripts: Counter[str] = Counter()
    transcript_by_id: dict[str, str] = {}
    hashes: defaultdict[str, list[str]] = defaultdict(list)
    referenced: set[Path] = set()
    id_column = "audio_id"
    for row in rows:
        audio_id = (row.get(id_column) or row.get("audio_id") or "").strip()
        audio_value = (row.get("audio_path") or "").strip()
        transcript = row.get("transcript") or ""
        errors: list[str] = []
        warnings: list[str] = []
        ids[audio_id.casefold()] += 1
        names[Path(audio_value).name.casefold()] += 1
        if transcript.strip():
            transcripts[transcript] += 1
        transcript_by_id[audio_id] = transcript
        item: dict[str, Any] = {"dataset": name, "audio_id": audio_id, "audio_path": audio_value, "status": "valid",
                                "errors": "", "warnings": "", "sha256": "", "duration_sec": "",
                                "actual_sample_rate": "", "channels": "", "transcript_chars": len(transcript),
                                "transcript_words": len(transcript.split())}
        if not audio_id:
            errors.append("missing_audio_id")
        if not transcript.strip():
            errors.append("empty_transcript")
        raw_duration = (row.get("duration_sec") or "").strip()
        if raw_duration:
            try:
                if float(raw_duration) <= 0:
                    errors.append("invalid_duration_metadata")
            except ValueError:
                errors.append("invalid_duration_metadata")
        raw_rate = (row.get("sample_rate") or "").strip()
        if raw_rate:
            try:
                if int(raw_rate) <= 0:
                    errors.append("invalid_sample_rate_metadata")
            except ValueError:
                errors.append("invalid_sample_rate_metadata")
        if "\ufffd" in transcript or any(0xD800 <= ord(ch) <= 0xDFFF for ch in transcript):
            errors.append("unicode_encoding_marker")
        for optional in ("language_type", "contains_slang", "noise_level"):
            if optional not in row or not (row.get(optional) or "").strip():
                warnings.append(f"optional_{optional}_missing")
        path: Path | None = None
        try:
            path = safe_audio_path(audio_root, audio_value)
            referenced.add(path)
            if not path.is_file():
                errors.append("missing_audio_file")
            elif path.stat().st_size == 0:
                errors.append("empty_audio_file")
            else:
                try:
                    audio = inspect_wav(path)
                    digest = sha256(path)
                    hashes[digest].append(audio_id)
                    item.update(sha256=digest, duration_sec=f"{audio['duration_sec']:.6f}",
                                actual_sample_rate=audio["sample_rate"], channels=audio["channels"])
                    declared_duration = (row.get("duration_sec") or "").strip()
                    declared_rate = (row.get("sample_rate") or "").strip()
                    if declared_duration:
                        try:
                            if abs(float(declared_duration) - audio["duration_sec"]) > max(0.1, audio["duration_sec"] * 0.01):
                                warnings.append("duration_metadata_mismatch")
                        except ValueError:
                            errors.append("invalid_duration_metadata")
                    if declared_rate:
                        try:
                            if int(declared_rate) != audio["sample_rate"]:
                                warnings.append("sample_rate_metadata_mismatch")
                        except ValueError:
                            errors.append("invalid_sample_rate_metadata")
                except (OSError, EOFError, ValueError, wave.Error) as exc:
                    errors.append(f"unreadable_audio:{type(exc).__name__}")
        except (OSError, ValueError) as exc:
            errors.append(f"invalid_audio_path:{type(exc).__name__}")
        item["errors"] = ";".join(errors)
        item["warnings"] = ";".join(warnings)
        if errors:
            item["status"] = "invalid"
        report.append(item)
    for item in report:
        if ids[item["audio_id"].casefold()] > 1:
            item["errors"] = (item["errors"] + ";" if item["errors"] else "") + "duplicate_audio_id"
            item["status"] = "invalid"
        if names[Path(item["audio_path"]).name.casefold()] > 1:
            item["errors"] = (item["errors"] + ";" if item["errors"] else "") + "duplicate_filename"
            item["status"] = "invalid"
        row_transcript = transcript_by_id.get(item["audio_id"], "")
        if row_transcript and transcripts[row_transcript] > 1:
            item["warnings"] = (item["warnings"] + ";" if item["warnings"] else "") + "duplicate_transcript"
    duplicate_hashes = {digest: values for digest, values in hashes.items() if len(values) > 1}
    for item in report:
        if item["sha256"] in duplicate_hashes:
            item["warnings"] = (item["warnings"] + ";" if item["warnings"] else "") + "duplicate_audio_content"
    actual_files = {p.resolve() for p in audio_root.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"}
    for path in sorted(actual_files - referenced):
        report.append({"dataset": name, "audio_id": "", "audio_path": str(path.relative_to(audio_root)),
                       "status": "orphan", "errors": "audio_without_metadata", "warnings": "", "sha256": "",
                       "duration_sec": "", "actual_sample_rate": "", "channels": "", "transcript_chars": "",
                       "transcript_words": ""})
    valid_count = sum(item["status"] == "valid" for item in report)
    summary = {"dataset": name, "metadata_rows": len(rows), "valid_recordings": valid_count,
               "invalid_rows": sum(item["status"] == "invalid" for item in report),
               "orphan_audio_files": sum(item["status"] == "orphan" for item in report),
               "duplicate_audio_ids": sum(count > 1 for count in ids.values()),
               "duplicate_filenames": sum(count > 1 for count in names.values()),
               "duplicate_transcript_groups": sum(count > 1 for count in transcripts.values()),
               "duplicate_transcript_rows": sum(count - 1 for count in transcripts.values() if count > 1),
               "recordings_with_duplicate_transcripts": sum(count for count in transcripts.values() if count > 1),
               "duplicate_audio_hash_groups": len(duplicate_hashes),
               "duplicate_audio_hash_rows": sum(len(values) - 1 for values in duplicate_hashes.values()),
               "warnings": sum(bool(item["warnings"]) for item in report)}
    return report, summary


def duplicate_transcript_report(manifest: Path, audio_root: Path) -> list[dict[str, str]]:
    rows = read_csv(manifest)
    counts = Counter(row.get("transcript", "") for row in rows if row.get("transcript", "").strip())
    repeated = sorted(text for text, count in counts.items() if count > 1)
    group_ids = {text: f"TRANSCRIPT_{index:04d}" for index, text in enumerate(repeated, 1)}
    result: list[dict[str, str]] = []
    for row in rows:
        transcript = row.get("transcript", "")
        if transcript not in group_ids:
            continue
        path = safe_audio_path(audio_root, row["audio_path"])
        result.append({"duplicate_group_id": group_ids[transcript], "audio_id": row.get("audio_id", ""),
                       "source_utterance_id": row.get("source_utterance_id", ""),
                       "speaker_id": row.get("speaker_id", ""), "audio_path": row.get("audio_path", ""),
                       "sha256": sha256(path) if path.is_file() else "", "transcript": transcript})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate custom and OpenSLR datasets independently")
    parser.add_argument("--custom-dir", type=Path, default=CUSTOM)
    parser.add_argument("--openslr-dir", type=Path, default=OPENSLR)
    args = parser.parse_args()
    setup_logging()
    REPORTS.mkdir(parents=True, exist_ok=True)
    custom, custom_summary = validate_one("custom", args.custom_dir / "metadata.csv", args.custom_dir / "raw_audio")
    open_rows, open_summary = validate_one("openslr_63_female", args.openslr_dir / "metadata.csv",
                                           args.openslr_dir / "raw" / "female")
    write_csv(REPORTS / "custom_validation.csv", custom, OUTPUT_FIELDS)
    write_csv(REPORTS / "openslr_validation.csv", open_rows, OUTPUT_FIELDS)
    repeated = duplicate_transcript_report(args.openslr_dir / "metadata.csv", args.openslr_dir / "raw" / "female")
    write_csv(REPORTS / "openslr_duplicate_transcripts.csv", repeated)
    summary = {"custom": custom_summary, "openslr_63_female": open_summary}
    (REPORTS / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
