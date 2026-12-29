from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Literal

WhitespacePolicy = Literal["collapse", "preserve", "remove"]
PunctuationPolicy = Literal["preserve", "strip_edge", "remove"]


@dataclass(frozen=True)
class NormalizerConfig:
    unicode_form: str = "NFC"
    casefold: bool = True
    whitespace_policy: WhitespacePolicy = "collapse"
    punctuation_policy: PunctuationPolicy = "strip_edge"


class BasicNormalizer:
    """Conservative text normalization; it does not apply linguistic equivalences."""

    def __init__(self, config: NormalizerConfig | None = None):
        self.config = config or NormalizerConfig()
        if self.config.unicode_form not in ("NFC", "none"):
            raise ValueError(f"Unsupported Unicode normalization form: {self.config.unicode_form}")
        if self.config.whitespace_policy not in ("collapse", "preserve", "remove"):
            raise ValueError(f"Unsupported whitespace policy: {self.config.whitespace_policy}")
        if self.config.punctuation_policy not in ("preserve", "strip_edge", "remove"):
            raise ValueError(f"Unsupported punctuation policy: {self.config.punctuation_policy}")

    @staticmethod
    def _numeric_punctuation(text: str, index: int, *, edge: bool) -> bool:
        before = index > 0 and text[index - 1].isdigit()
        after = index + 1 < len(text) and text[index + 1].isdigit()
        if text[index] == ".":
            return before or after
        return (before or after) if edge else (before and after)

    @classmethod
    def _punctuation(cls, token: str, policy: PunctuationPolicy) -> str:
        if policy == "preserve":
            return token
        if policy == "remove":
            return "".join(char for i, char in enumerate(token)
                           if not unicodedata.category(char).startswith("P")
                           or cls._numeric_punctuation(token, i, edge=False))
        start, end = 0, len(token)
        while start < end and unicodedata.category(token[start]).startswith("P"):
            if cls._numeric_punctuation(token, start, edge=True):
                break
            start += 1
        while end > start and unicodedata.category(token[end - 1]).startswith("P"):
            if cls._numeric_punctuation(token, end - 1, edge=True):
                break
            end -= 1
        return token[start:end]

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if self.config.unicode_form != "none":
            text = unicodedata.normalize(self.config.unicode_form, text)
        if self.config.casefold:
            text = text.casefold()
            if self.config.unicode_form != "none":
                text = unicodedata.normalize(self.config.unicode_form, text)
        if self.config.punctuation_policy != "preserve":
            text = " ".join(self._punctuation(token, self.config.punctuation_policy)
                            for token in text.split()) if self.config.whitespace_policy != "preserve" else "".join(
                                self._punctuation(token, self.config.punctuation_policy)
                                for token in _split_keep_whitespace(text))
        if self.config.whitespace_policy == "collapse":
            return " ".join(text.split())
        if self.config.whitespace_policy == "remove":
            return "".join(text.split())
        return text


def _split_keep_whitespace(text: str) -> list[str]:
    parts: list[str] = []
    current = ""
    is_space: bool | None = None
    for char in text:
        char_is_space = char.isspace()
        if is_space is not None and char_is_space != is_space:
            parts.append(current)
            current = ""
        current += char
        is_space = char_is_space
    if current:
        parts.append(current)
    return parts
