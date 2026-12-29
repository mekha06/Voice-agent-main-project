from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class EditCounts:
    reference_count: int
    hypothesis_count: int
    correct_units: int
    substitutions: int
    deletions: int
    insertions: int

    @property
    def total_errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float | None:
        return self.total_errors / self.reference_count if self.reference_count else None

    @property
    def percentage(self) -> float | None:
        rate = self.rate
        return rate * 100.0 if rate is not None else None

    def to_dict(self, metric: str) -> dict[str, int | float | str | bool | None]:
        result = asdict(self)
        result.update(total_errors=self.total_errors, rate=self.rate, percentage=self.percentage,
                      defined=self.reference_count > 0,
                      undefined_reason=None if self.reference_count else "empty_reference")
        result[metric] = self.rate
        result[f"{metric}_percent"] = self.percentage
        aliases = {"wer": "word", "cer": "character", "ger": "grapheme"}
        if metric in aliases:
            result[f"reference_{aliases[metric]}_count"] = self.reference_count
            result[f"hypothesis_{aliases[metric]}_count"] = self.hypothesis_count
            result[f"correct_{aliases[metric]}s"] = self.correct_units
        return result


def levenshtein_distance(reference: Sequence[T], hypothesis: Sequence[T]) -> int:
    """Return unit Levenshtein distance using O(min(n, m)) memory."""
    if len(reference) < len(hypothesis):
        short, long = reference, hypothesis
    else:
        short, long = hypothesis, reference
    previous = list(range(len(short) + 1))
    for i, right in enumerate(long, 1):
        current = [i]
        for j, left in enumerate(short, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def edit_counts(reference: Sequence[T], hypothesis: Sequence[T]) -> EditCounts:
    """Align units and count edits.

    Ties resolve in this order: exact match, substitution, deletion, insertion.
    Substitution is preferred over a delete/insert pair when edit costs tie.
    """
    n, m = len(reference), len(hypothesis)
    costs = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        costs[i][0] = i
    for j in range(1, m + 1):
        costs[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            costs[i][j] = min(costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                              costs[i - 1][j] + 1, costs[i][j - 1] + 1)
    correct = substitutions = deletions = insertions = 0
    i, j = n, m
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1] and costs[i][j] == costs[i - 1][j - 1]:
            correct += 1
            i -= 1
            j -= 1
        elif i and j and costs[i][j] == costs[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return EditCounts(n, m, correct, substitutions, deletions, insertions)
