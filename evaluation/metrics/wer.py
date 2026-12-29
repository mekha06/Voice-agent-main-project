from __future__ import annotations

from .edit_distance import edit_counts


def compute_wer(reference: str, hypothesis: str) -> dict[str, int | float | str | bool | None]:
    """Compute WER with Unicode-whitespace tokenization; punctuation stays attached."""
    if not isinstance(reference, str) or not isinstance(hypothesis, str):
        raise TypeError("reference and hypothesis must be strings")
    return edit_counts(reference.split(), hypothesis.split()).to_dict("wer")
