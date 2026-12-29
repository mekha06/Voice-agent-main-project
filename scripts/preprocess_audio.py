from __future__ import annotations

import argparse
import logging
import math
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from scripts.common import CUSTOM, OPENSLR, inspect_wav, read_csv, setup_logging, write_csv


def safe_filename(audio_id: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", audio_id).strip("._")
    if not name:
        raise ValueError("audio_id cannot form a safe output filename")
    return name + ".wav"


def to_mono_pcm16(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 2:
        data = samples.astype(np.float64).mean(axis=1)
    else:
        data = samples.astype(np.float64)
    if np.issubdtype(samples.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(samples.dtype).max + 1) / 2
        data -= midpoint
    if np.issubdtype(samples.dtype, np.floating):
        data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
        data = np.clip(data, -1.0, 1.0) * 32767.0
    elif samples.dtype.itemsize > 2:
        data = data / max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max) * 32767.0
    return np.clip(np.rint(data), -32768, 32767).astype(np.int16)


def convert(source: Path, target: Path, expected_duration: float | None = None) -> dict[str, Any]:
    if target.exists():
        info = inspect_wav(target)
        if (info["sample_rate"] == 16000 and info["channels"] == 1 and
                info["sample_width"] == 2 and info["compression"] == "NONE"):
            if expected_duration is not None and abs(info["duration_sec"] - expected_duration) > max(0.1, expected_duration * 0.01):
                raise ValueError("existing processed file has unexpected duration")
            return info
    rate, samples = wavfile.read(str(source))
    if rate <= 0 or samples.size == 0:
        raise ValueError("source has no audio samples")
    mono = to_mono_pcm16(samples)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // divisor, rate // divisor).astype(np.int16)
    target.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(target), 16000, mono)
    output = inspect_wav(target)
    if (output["sample_rate"] != 16000 or output["channels"] != 1 or
            output["sample_width"] != 2 or output["compression"] != "NONE"):
        raise ValueError("output does not meet mono 16 kHz PCM16 requirements")
    if expected_duration is not None and abs(output["duration_sec"] - expected_duration) > max(0.1, expected_duration * 0.01):
        raise ValueError("conversion changed duration beyond tolerance")
    return output


def process(rows: list[dict[str, str]], source_root: Path, output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    manifest: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for row in rows:
        source = (source_root / row["audio_path"]).resolve()
        target_name = safe_filename(row["audio_id"])
        target = output_dir / target_name
        try:
            if not source.is_file():
                raise FileNotFoundError(row["audio_path"])
            expected = float(row["duration_sec"]) if row.get("duration_sec", "").strip() else None
            details = convert(source, target, expected)
            output_row = dict(row)
            output_row.update(processed_audio_path=target_name, processed_sample_rate=details["sample_rate"],
                              processed_channels=details["channels"], processed_duration_sec=f"{details['duration_sec']:.6f}",
                              processed_sample_width=details["sample_width"],
                              processed_compression=details["compression"])
            manifest.append(output_row)
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            logging.error("Conversion failed for %s (%s): %s", row.get("audio_id", ""), row.get("audio_path", ""), exc)
            failures.append({"audio_id": row.get("audio_id", ""), "audio_path": row.get("audio_path", ""), "error": str(exc)})
    return manifest, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert custom and selected OpenSLR clips to mono 16 kHz PCM16 WAV")
    parser.add_argument("--custom-dir", type=Path, default=CUSTOM)
    parser.add_argument("--openslr-dir", type=Path, default=OPENSLR)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--custom-only", action="store_true")
    args = parser.parse_args()
    setup_logging()
    datasets = [("custom", args.custom_dir, args.custom_dir / "metadata.csv", args.custom_dir / "raw_audio")]
    if not args.custom_only:
        datasets.append(("openslr_63_female", args.openslr_dir,
                         args.openslr_dir / f"sample_{args.sample_size}.csv", args.openslr_dir / "raw" / "female"))
    all_failures: list[dict[str, str]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for name, dataset_dir, manifest_path, source_root in datasets:
        rows = read_csv(manifest_path)
        output_dir = dataset_dir / "processed_audio"
        processed, failures = process(rows, source_root, output_dir)
        write_csv(dataset_dir / "processed_metadata.csv", processed)
        all_failures.extend(dict(dataset=name, **item) for item in failures)
        summaries[name] = {"selected_or_available_rows": len(rows), "verified_processed_files": len(processed),
                           "failed_files": len(failures), "sample_rate_hz": 16000, "channels": 1,
                           "sample_width_bits": 16, "compression": "NONE",
                           "source_audio_duration_sec": sum(float(row["duration_sec"]) for row in rows
                                                             if row.get("duration_sec", "").strip()),
                           "unique_transcript_texts": len({row.get("transcript", "") for row in rows}),
                           "speakers_represented": len({row["speaker_id"] for row in rows
                                                         if row.get("speaker_id", "").strip()})}
        print(f"{name}: processed {len(processed)}; failed {len(failures)}")
    if all_failures:
        write_csv(Path("reports/preprocessing_failures.csv"), all_failures)
    report_path = Path("reports/audio_preprocessing_summary.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    report_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
