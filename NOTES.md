# Natural-Sounding Bolna Voice Agents — Engineering Notes

## 1. Moments Picked & Why

1. **Caller-Driven — Loan Distress Empathy (`infer_caller_prosody`):**

   * *Before:* When a caller says *"I lost my job last month. I can't pay this week."*, Bolna responds immediately at the same brisk pace (`speed=1.0`, `pause_before_ms=0`) as a routine query.

   * *After:* Detecting distress cues on the caller turn sets turn prosody (`pause_before_ms=350`, `speed=0.86`, `empathy_pause_after_ms=500`), giving a natural 350 ms breath before speaking slower and softer, then pausing 500 ms after *"I'm really sorry to hear that."* before offering options. Normal turns stay at `speed=1.0`, `pause_before_ms=0` with **zero added first-word latency**.

2. **Agent-Driven — Indian Rupees & Booking IDs (`ProsodyStreamProcessor`):**

   * *Before:* Amounts like `₹1,24,500` and IDs like `BK-9482-731` are streamed directly to TTS at full speed and can be split mid-token across LLM chunks (`"₹1,"` + `"24,500"` or `"BK-"` + `"9482-731"`).

   * *After:* `ProsodyStreamProcessor` flushes normal prose immediately (zero TTFA delay), holds only incomplete boundary tokens (`₹1,2`, `BK-94`, `[pause:`), expands `₹1,24,500` to `"one lakh twenty-four thousand five hundred rupees"` (`speed=0.88`, `80ms`/`140ms` pauses), and groups `BK-9482-731` into `"B K"` / `"9 4 8 2"` / `"7 3 1"` with `120ms` pauses.

## 2. How It Works Inside the Real Call Pipeline

* `bolna/agent_manager/task_manager.py`:

  * `_process_conversation_task` infers `TurnProsody` once per caller turn and attaches a `ProsodyStreamProcessor` to `meta_info`.

  * `_handle_llm_output` feeds streamed LLM chunks through `ProsodyStreamProcessor` and dispatches `ProsodySegment`s to `_synthesize` with `spoken_text`, `display_text`, `prosody_speed`, `pause_before_ms`, and `pause_after_ms`.

  * `__store_into_history` runs `strip_prosody_tags` so no tone directives or spoken expansions ever enter `ConversationHistory` or transcripts.

* `bolna/synthesizer/openai_synthesizer.py` & `bolna/synthesizer/pcm_shaping.py`:

  * Added `silence_pcm(sample_rate, duration_ms)` and per-segment `prosody_speed` / `pause_before_ms` / `pause_after_ms` / `display_text` handling inside `_generate_pcm_stream_loop`, preserving `stopped()` barge-in cancellation and `MarkEventMetaData` tracking on clean `display_text`.

## 3. What We Tried & Changed

* *Initial idea:* Buffering full sentences in `ProsodyStreamProcessor` before flushing to TTS.

* *Why we changed course:* Sentence buffering would delay first-word audio (TTFA) on normal turns. Instead, `_split_ready` flushes safe prose immediately on chunk 1 and only holds back trailing incomplete entity/tag prefixes (`_INCOMPLETE_TAIL_RE`), while Moment 1 splits only the first empathy sentence when a sentence-end arrives.

* *Bug caught during testing:* Entity segments emitted after an earlier flushed chunk initially received `pause_before_ms=0` because `out` was empty for that chunk; fixed so entity segments always get an `80ms` lead pause when not already preceded by a turn-opening pause.

## 4. One Interrupted Turn Trace (Text)

* **Caller:** `"I lost my job last month. I can't pay this week."`

* **What the LLM wrote:** `"I'm really sorry to hear that. There's no pressure to sort it out today. I can check whether we can move the date."`

* **What TTS was sent:**

  1. `spoken_text="I'm really sorry to hear that."`, `speed=0.86`, `pause_before_ms=350`, `pause_after_ms=500` *(mark `m1` acked)*

  2. `spoken_text="There's no pressure to sort it out today. I can check whether we can move the date."`, `speed=0.90`, `pause_before_ms=0` *(cleared on barge-in)*

* **What `ConversationHistory` kept after barge-in:** `"I'm really sorry to hear that."`

* **What the transcript shows:** `"I'm really sorry to hear that."` *(zero tone tags, zero spoken-number artifacts)*

## 5. What's Still Unsolved / Next Steps

* Per-segment `speed` and `silence_pcm` are wired into `OpenAISynthesizer`; extending the same `prosody_speed` / `pause_before_ms` / `pause_after_ms` hooks to `CartesiaSynthesizer`, `ElevenLabsSynthesizer`, and `SarvamSynthesizer` is straightforward.

* Prosody currently infers distress/urgency from lexical cues; adding acoustic energy/pitch/speaking-rate features from the incoming audio stream would catch flatly worded frustration too.

## 6. How AI Tools Were Used & Checked

* Used an AI coding assistant to map `task_manager.py` / `openai_synthesizer.py` / `mark_event_meta_data.py`, draft `prosody_stream.py`, and generate unit tests. Verified every line by running `py_compile` and `pytest` (`tests/test_prosody_pipeline.py`, 6/6 passing) and checking `MarkEventMetaData` + `ConversationHistory` behavior directly against the repo.

## 7. Run Tests (1 Command)

```
python3 -m pytest -o addopts="" --noconftest -v tests/test_prosody_pipeline.py

```