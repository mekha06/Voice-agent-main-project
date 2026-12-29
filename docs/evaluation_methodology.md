# Phase 2A speech recognition evaluation methodology

## Scope and compatibility

This package evaluates transcripts only. It does not load, download, or invoke STT models. The new API is under `evaluation/`; the existing `agent.evaluation.score` API and `python -m agent score` command remain intact. This checkout has no top-level `evaluate.py` or `benchmark.py`: the legacy CLI and its benchmark command live in `agent/__main__.py`. No benchmark command is used here.

## Metrics

For a reference with `N` units and an optimal Levenshtein alignment:

```text
WER = (S + D + I) / N_words
CER = (S + D + I) / N_code_points
GER = (S + D + I) / N_extended_grapheme_clusters
```

`S`, `D`, and `I` are substitutions, deletions, and insertions. Correct units and all edit counts are also returned. Rates are ratios and percentages are provided separately. A rate can exceed 100% when insertions add more errors than the reference has units.

Raw WER tokenizes with Python Unicode whitespace splitting. Punctuation remains attached to tokens, and raw WER is case sensitive. Raw CER compares Unicode code points and, by default, counts spaces, punctuation, combining marks, joiners, and symbols. Its `preserve`, `collapse`, and `remove` whitespace policies are explicit. Raw GER uses the same whitespace policy and segments text with `regex`'s Unicode extended grapheme-cluster expression `\X` (tested and pinned to regex 2026.5.9). A grapheme cluster is a Unicode text unit and is not assumed to equal a Malayalam syllable.

The alignment tie order is deterministic: exact match, substitution, deletion, insertion. If equal-cost paths remain, substitution is preferred over a delete-plus-insert path. Corpus rates sum edit counts and reference units across clips before dividing; they are not averages of clip percentages.

## Independent metric check

Controlled WER and CER cases are cross-checked against jiwer 4.0.0 using the same single-sentence reduction and word/code-point transforms. The controlled comparisons match in rate and edit counts. GER is implemented separately because jiwer does not provide the `regex` extended-grapheme segmentation policy used here. Unicode normalization is deliberately applied only in the normalized pass, so raw results can differ from NFC-normalized values.

## Raw and basic-normalized results

Each clip and corpus gets both raw and normalized WER, CER, and GER. The raw text is retained unchanged. The Phase 2A basic normalizer applies NFC, case folding, whitespace collapse, and configurable edge-punctuation stripping. It preserves Malayalam code points, joiners, interior punctuation and punctuation adjacent to digits. It contains no transliteration, slang, spelling, semantic, or contextual equivalences. Set punctuation to `preserve` or `remove`, and whitespace to `preserve`, `collapse`, or `remove`, in `configs/evaluation.yaml`.

Numbers are not rewritten. For example, `10` and `11` remain different; numeric separators and decimal points adjacent to digits are retained by punctuation removal. Punctuation-only strings may normalize to empty. If that leaves a clip with zero normalized reference units, that clip's normalized rate is `null` with an explicit `empty_reference` reason, not a zero score. Corpus rates remain defined when their summed reference denominator is nonzero.

## Inputs, matching, and empty cases

Evaluation joins CSV rows by exact `audio_id`, rejects duplicate IDs, missing/extra prediction IDs, mixed datasets in one call, and missing transcript values. A `prediction_status` of `failed`, `error`, `timeout`, or similar raises `PredictionFailureError`. An empty string with a success status is a valid empty transcript and is scored as deletions. An empty reference has defined edit counts but an undefined per-clip rate; both empty also has an undefined rate. This avoids converting undefined results into misleading zero error.

Case, script, spacing, numbers, repeat words and punctuation are preserved in raw results. Malayalam code-point spelling and chillu variants may score differently. NFC only canonicalizes Unicode composition; it does not establish transliteration or linguistic equivalence. Case folding primarily affects Latin script because Malayalam has no case distinction.

## Limitations and later phases

Lexical rates do not capture semantic correctness, intent, negation, entities, pronunciation, confidence, latency, conversational success, or whether a critical number changed in context. GER improves the unit granularity for combining sequences but does not solve Malayalam linguistic equivalence. The current normalizer is intentionally conservative. Reviewed transliteration and spelling rules, slang recall, intent/entity labels, semantic measures, confidence intervals, and category-wise reporting belong to later subphases. Do not tune normalizer rules on evaluation references.

The private `reports/evaluation/evaluation_manifest.json` stores IDs and SHA-256 hashes of the 140 reference strings and processed recordings, but not the transcripts. Reports remain under the Git-ignored `reports/` directory.
