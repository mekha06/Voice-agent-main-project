# Evaluation architecture

The current implementation lives in `agent/evaluation/`; the baseline entry points remain `python -m agent score` and the scorer's `score`/`from_csv` functions. There is no top-level `evaluate.py` in this repository.

Current coverage includes raw, basic, normalized and relaxed WER/CER/GER, Unicode NFC, a versioned set of explicit variants, Malayalam digit/number normalization, and per-recording errors. Keep this evaluation-only normalization separate from production slang correction in `app/normalization/`.

For the next evaluation phase, add independent, versioned layers and annotation files rather than adding unreviewed substitutions to the current normalizer:

1. Keep raw WER/CER as immutable baselines. Add normalized WER/CER and Malayalam grapheme error rate with documented rule versions.
2. Store reviewed spelling, transliteration, number, and spacing judgments as scoped evaluation equivalences. Do not normalize semantic differences, changed numbers, negation, or clinically relevant values away.
3. Add labeled slices for code mixing, slang, language, duration, speaker, and noise where those labels are actually present.
4. Measure slang recall, semantic similarity, intent preservation, critical entity accuracy, inference latency, and real-time factor as separate metrics with explicit denominators.
5. Use paired bootstrap confidence intervals at recording level and retain per-recording outputs so reviewers can inspect errors.
6. Freeze annotation guidance and equivalence resources before comparing systems. Keep references inaccessible to runtime correction modules.

The current scorer does not implement semantic similarity, intent or entity metrics, slang recall, category reports, confidence intervals, corpus-level latency summaries, or structured code-mixed slices. It also does not validate annotator agreement or model confidence calibration. These need reviewed labels and a later phase; no mappings are inferred in this data phase.
