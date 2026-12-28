# System architecture and milestones

Use a single Python repository with replaceable modules. On a student CPU machine, load one model at a time for experiments. Add a web service once the offline path works. Keep the evaluator independent of the live agent.

## Implemented offline path

    data/metadata.csv + data/raw_audio/
          → agent/dataset.py   validate and convert to mono PCM16 WAV at 16 kHz
          → agent/stt.py       local Faster-Whisper adapter
          → predictions.csv    audio_id and prediction
          → agent/evaluation/ + human references
          → report.json        per-clip and corpus results

agent/__main__.py coordinates commands. tests/ contains the regression suite and examples/ contains fictional CSVs. The recognizer receives only audio. Keep unmodified predictions for every experiment.

## Planned conversation path

    Browser microphone → FastAPI WebSocket → voice activity detection
      → speech recognition → Malayalam text correction → dialogue state
      → approved hospital information retrieval or appointment tool
      → response draft → PMVG verification → speech synthesis → browser
                              ↓ on uncertainty
                      clarify or hand off

1. **Speech baseline.** Match all available clips, review a five-clip trial, then compare models on identical recordings. Record hardware, versions, timing and failures. Treat about 40 clips as a pilot. Keep a separate unseen set before tuning corrections. Group related recordings and augmentations together.
2. **Evaluation and correction.** Add evaluation/annotations.csv keyed by audio_id for expected intent, exact entities, negation and slang. Compare mixed-language slices, slang recall and critical values. Freeze reviewed script and number equivalences before comparison. Compare original and corrected outputs separately. Never use the expected transcript to correct predictions. Report slice sizes.
3. **Text-only assistant.** Add agent/dialogue, agent/retrieval and agent/tools. Test FAQ retrieval on approved, dated documents with source IDs. Begin with BM25 and measure whether multilingual embeddings improve recall. Use a fictional appointment store in SQLite. Require confirmation before writes and prevent duplicate bookings on retries.
4. **Verification.** Add agent/verification. PMVG receives the draft, supporting passages, confirmed fields and tool receipt. Return approved text, a clarification request or handoff. Reject unsupported facts, changed times, contradictions and booking claims without a receipt. Test these cases before speech output. Keep medical advice outside the administrative pilot.
5. **Live loop.** Add agent/audio, agent/tts and agent/api. Benchmark VAD, Malayalam pronunciation, time to first audio, interruptions and recovery. Start with a browser. Defer phone integration until the browser loop passes. Before real use, review access controls, consent, retention, logs and load tests.

## Three-person workflow

The speech owner runs conversion and STT. The language owner prepares annotation rules and a fictional FAQ set. The integration owner builds regression cases for changed times, negation and missing evidence. Review errors together before selecting a model. Keep reference labels outside the runtime interfaces.
