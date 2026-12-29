from __future__ import annotations

import regex

from .cer import WhitespacePolicy, apply_whitespace_policy
from .edit_distance import edit_counts


def grapheme_clusters(text: str) -> list[str]:
    """Segment Unicode extended grapheme clusters using regex's ``\X``."""
    return regex.findall(r"\X", text)


def compute_ger(reference: str, hypothesis: str,
                whitespace_policy: WhitespacePolicy = "preserve") -> dict[str, int | float | str | bool | None]:
    if not isinstance(reference, str) or not isinstance(hypothesis, str):
        raise TypeError("reference and hypothesis must be strings")
    ref = grapheme_clusters(apply_whitespace_policy(reference, whitespace_policy))
    hyp = grapheme_clusters(apply_whitespace_policy(hypothesis, whitespace_policy))
    return edit_counts(ref, hyp).to_dict("ger")
