from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from scripts.common import CUSTOM, OPENSLR, read_csv, setup_logging, write_csv


def distribution(values: list[Any]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values if value not in (None, "")).items()))


def dataset_stats(name: str, manifest: Path, validation: Path) -> dict[str, Any]:
    rows = read_csv(manifest)
    validation_rows = read_csv(validation)
    status = {row["audio_id"]: row["status"] for row in validation_rows if row.get("audio_id")}
    valid_rows = [row for row in rows if status.get(row["audio_id"]) == "valid"]
    actual = {row["audio_id"]: row for row in validation_rows if row.get("audio_id")}
    durations = [float(actual[row["audio_id"]]["duration_sec"]) for row in valid_rows
                 if actual.get(row["audio_id"], {}).get("duration_sec", "")]
    word_counts = [len(row.get("transcript", "").split()) for row in valid_rows]
    char_counts = [len(row.get("transcript", "")) for row in valid_rows]
    numeric = {"total_duration_sec": sum(durations), "average_duration_sec": statistics.mean(durations) if durations else None,
               "median_duration_sec": statistics.median(durations) if durations else None,
               "min_duration_sec": min(durations) if durations else None, "max_duration_sec": max(durations) if durations else None,
               "average_transcript_words": statistics.mean(word_counts) if word_counts else None,
               "median_transcript_words": statistics.median(word_counts) if word_counts else None,
               "average_transcript_chars": statistics.mean(char_counts) if char_counts else None}
    numeric["median_transcript_chars"] = statistics.median(char_counts) if char_counts else None
    return {"dataset": name, "total_recordings": len(rows), "valid_recordings": len(valid_rows),
            "invalid_or_missing_recordings": len(rows) - len(valid_rows), **numeric,
            "sample_rate_distribution": distribution([row.get("actual_sample_rate", row.get("sample_rate", "")) for row in validation_rows if row.get("audio_id") and row.get("status") == "valid"]),
            "channel_distribution": distribution([row.get("channels", "") for row in validation_rows if row.get("audio_id") and row.get("status") == "valid"]),
            "transcript_word_count": {"min": min(word_counts) if word_counts else None, "max": max(word_counts) if word_counts else None},
            "transcript_character_count": {"min": min(char_counts) if char_counts else None, "max": max(char_counts) if char_counts else None},
            "language_distribution": distribution([row.get("language_type", "") for row in rows]),
            "slang_distribution": distribution([row.get("contains_slang", "") for row in rows]),
            "noise_distribution": distribution([row.get("noise_level", "") for row in rows]),
            "speaker_distribution": distribution([row.get("speaker_id", "") for row in rows])}


def make_plots(custom_manifest: Path, open_manifest: Path, stats: dict[str, dict[str, Any]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    datasets = [("custom", read_csv(custom_manifest)), ("openslr_63_female", read_csv(open_manifest))]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, rows in datasets:
        vals = [float(row["duration_sec"]) for row in rows if row.get("duration_sec", "").strip()]
        if vals:
            ax.hist(vals, bins=20 if name != "custom" else 10, alpha=0.55, label=name)
    ax.set(title="Audio duration distribution", xlabel="Duration (seconds)", ylabel="Recordings")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "audio_duration_distribution.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, values in ((name, value["sample_rate_distribution"]) for name, value in stats.items()):
        rates = {int(k): v for k, v in values.items() if k}
        ax.plot(list(rates), list(rates.values()), marker="o", label=name)
    ax.set(title="Sample rate distribution", xlabel="Sample rate (Hz)", ylabel="Recordings"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "sample_rate_distribution.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, rows in datasets:
        vals = [len(row.get("transcript", "")) for row in rows]
        ax.hist(vals, bins=20, alpha=0.55, label=name)
    ax.set(title="Transcript length distribution", xlabel="Characters", ylabel="Recordings"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "transcript_length_distribution.png", dpi=150); plt.close(fig)
    custom_lang = stats["custom"]["language_distribution"]
    fig, ax = plt.subplots(figsize=(7, 4))
    if custom_lang:
        ax.bar(list(custom_lang), list(custom_lang.values()))
    ax.set(title="Custom dataset language labels", xlabel="Label", ylabel="Recordings")
    fig.tight_layout(); fig.savefig(out / "custom_language_distribution.png", dpi=150); plt.close(fig)
    names = list(stats)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, [stats[name]["total_recordings"] for name in names])
    ax.set(title="Dataset size comparison", ylabel="Recordings")
    fig.tight_layout(); fig.savefig(out / "dataset_size_comparison.png", dpi=150); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize dataset distributions and produce compact plots")
    parser.add_argument("--custom-dir", type=Path, default=CUSTOM)
    parser.add_argument("--openslr-dir", type=Path, default=OPENSLR)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    setup_logging()
    stats = {
        "custom": dataset_stats("custom", args.custom_dir / "metadata.csv", args.reports_dir / "custom_validation.csv"),
        "openslr_63_female": dataset_stats("openslr_63_female", args.openslr_dir / "metadata.csv", args.reports_dir / "openslr_validation.csv"),
    }
    (args.reports_dir / "dataset_statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_rows = [{key: value for key, value in item.items() if not isinstance(value, dict)} for item in stats.values()]
    write_csv(args.reports_dir / "dataset_summary.csv", summary_rows)
    make_plots(args.custom_dir / "metadata.csv", args.openslr_dir / "metadata.csv", stats, args.reports_dir / "plots")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
