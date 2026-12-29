from __future__ import annotations

from typing import Literal

from .edit_distance import edit_counts

WhitespacePolicy = Literal["preserve", "collapse", "remove"]


def apply_whitespace_policy(text: str, policy: WhitespacePolicy) -> str:
    if policy == "preserve":
        return text
    if policy == "collapse":
        return " ".join(text.split())
    if policy == "remove":
        return "".join(text.split())
    raise ValueError(f"Unsupported whitespace policy: {policy}")


def compute_cer(reference: str, hypothesis: str,
                whitespace_policy: WhitespacePolicy = "preserve") -> dict[str, int | float | str | bool | None]:
    """Compute conventional CER over Unicode code points, not grapheme clusters."""
    if not isinstance(reference, str) or not isinstance(hypothesis, str):
        raise TypeError("reference and hypothesis must be strings")
    ref = apply_whitespace_policy(reference, whitespace_policy)
    hyp = apply_whitespace_policy(hypothesis, whitespace_policy)
    return edit_counts(list(ref), list(hyp)).to_dict("cer")
