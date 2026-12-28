"""Apply identical, whole-token rules to reference and hypothesis."""
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "resources"
RULES = json.loads((ROOT / "variants.json").read_text(encoding="utf-8"))
NUMBERS = json.loads((ROOT / "numbers.json").read_text(encoding="utf-8"))
DIGITS = str.maketrans("൦൧൨൩൪൫൬൭൮൯", "0123456789")
CHILLUS = {base + "്\u200d": letter for base, letter in zip("ണനരലളക", "ൺൻർൽൾൿ")}


def basic(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(word for token in text.split()
                    if (word := token.strip('.,!?।“”"')))


def normalize(text, *, relaxed=False):
    text = basic(text).translate(DIGITS)
    for old, new in CHILLUS.items():
        text = text.replace(old, new)
    result = []
    for word in text.split():
        for group in ("spacing", "spelling", "transliteration"):
            word = RULES[group].get(word, word)
        if relaxed:
            word = RULES["colloquial"].get(word, word)
        result.append(NUMBERS.get(word, word))
    return " ".join(result)


def relaxed(text):
    return normalize(text, relaxed=True)


def digit_tokens(text):
    return [word for word in text.split() if any(c.isdigit() for c in word)]
