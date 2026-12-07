"""Tests for streaming prosody, Indian currency/ID normalization, chunk splits, and barge-in history sync."""

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bolna.helpers.prosody_stream import (  # noqa: E402
    ProsodyStreamProcessor,
    TurnProsody,
    format_id_groups_spoken,
    format_rupees_spoken,
    indian_number_to_words,
    infer_caller_prosody,
    strip_prosody_tags,
)


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


pcm_shaping = _load_module("pcm_shaping", "bolna/synthesizer/pcm_shaping.py")


def test_normal_turn_has_zero_added_latency():
    prosody = infer_caller_prosody("Hi, can you check my account status?")
    assert prosody == TurnProsody(tone="neutral", speed=1.0, pause_before_ms=0, empathy_pause_after_ms=0)

    proc = ProsodyStreamProcessor(prosody)
    # First chunk of normal prose flushes immediately on arrival (no sentence buffering delay).
    segs = proc.feed("Sure, let me ", final=False)
    assert len(segs) == 1
    assert segs[0].spoken_text == "Sure, let me"
    assert segs[0].pause_before_ms == 0
    assert segs[0].speed == 1.0


def test_moment1_loan_distress_empathy_prosody_and_split_chunks():
    prosody = infer_caller_prosody("I lost my job last month. I can't pay this week.")
    assert prosody.tone == "empathetic"
    assert prosody.pause_before_ms == 350
    assert prosody.speed == 0.86
    assert prosody.empathy_pause_after_ms == 500

    proc = ProsodyStreamProcessor(prosody)
    chunks = [
        "I'm really ",
        "sorry to hear that. There's ",
        "no pressure to sort it out today.",
    ]
    emitted = []
    for idx, ch in enumerate(chunks):
        emitted.extend(proc.feed(ch, final=(idx == len(chunks) - 1)))

    # First chunk ("I'm really") flushes immediately with the 350ms opening pause (first word not delayed).
    assert emitted[0].spoken_text == "I'm really"
    assert emitted[0].pause_before_ms == 350
    assert emitted[0].speed == 0.86

    # The sentence boundary after "sorry to hear that." inserts the 500ms empathy pause.
    empathy_end = next(s for s in emitted if "sorry to hear that." in s.spoken_text)
    assert empathy_end.pause_after_ms == 500

    # Follow-up reassurance runs with pause_before_ms=0.
    follow = [s for s in emitted if "no pressure" in s.spoken_text or "today." in s.spoken_text]
    assert follow
    assert all(s.pause_before_ms == 0 for s in follow)


def test_moment2_indian_rupees_and_booking_id_split_across_chunks():
    assert indian_number_to_words(124500) == "one lakh twenty-four thousand five hundred"
    assert format_rupees_spoken("1,24,500") == "one lakh twenty-four thousand five hundred rupees"
    assert format_rupees_spoken("8,500.50") == "eight thousand five hundred rupees and fifty paise"
    assert format_id_groups_spoken("BK-9482-731") == ["B K", "9 4 8 2", "7 3 1"]

    # Split mid-currency ("₹1," / "24,5" / "00") and mid-ID ("BK-" / "9482-" / "731").
    chunks = [
        "Your refund of ₹1,",
        "24,5",
        "00 for booking ID BK-",
        "9482-",
        "731 is approved.",
    ]
    proc = ProsodyStreamProcessor(TurnProsody())

    # Chunk 1 flushes "Your refund of" immediately while holding incomplete "₹1,".
    first = proc.feed(chunks[0], final=False)
    assert [s.spoken_text for s in first] == ["Your refund of"]

    # Chunk 2 ("24,5") still ends inside the number, so nothing partial is spoken yet.
    second = proc.feed(chunks[1], final=False)
    assert second == []

    all_segs = list(first) + list(second)
    for idx in range(2, len(chunks)):
        all_segs.extend(proc.feed(chunks[idx], final=(idx == len(chunks) - 1)))

    spoken_all = [s.spoken_text for s in all_segs]
    assert "one lakh twenty-four thousand five hundred rupees" in spoken_all
    assert "B K" in spoken_all
    assert "9 4 8 2" in spoken_all
    assert "7 3 1" in spoken_all

    rupee_seg = next(s for s in all_segs if "lakh" in s.spoken_text)
    assert rupee_seg.display_text == "₹1,24,500"
    assert rupee_seg.speed == 0.88
    assert rupee_seg.pause_before_ms == 80
    assert rupee_seg.pause_after_ms == 140

    bk_first = next(s for s in all_segs if s.spoken_text == "B K")
    assert bk_first.display_text == "BK-9482-731"
    assert bk_first.pause_after_ms == 120

    # Display reconstruction keeps the clean human text with zero spoken-number or tag leakage.
    reconstructed_display = " ".join(s.display_text for s in all_segs if s.display_text)
    assert reconstructed_display == "Your refund of ₹1,24,500 for booking ID BK-9482-731 is approved."


def test_strip_prosody_tags_keeps_transcripts_and_history_clean():
    raw = "[pause:350ms] [speed:0.86] I'm really sorry to hear that. [pause:500ms] There's no pressure."
    assert strip_prosody_tags(raw) == "I'm really sorry to hear that. There's no pressure."


def test_silence_pcm_frame_alignment():
    pcm = pcm_shaping.silence_pcm(16000, 350)
    assert len(pcm) == 16000 * 2 * 350 // 1000
    assert set(pcm) == {0}
    assert pcm_shaping.silence_pcm(16000, 0) == b""


def test_interrupted_turn_keeps_only_heard_text_without_tone_leakage():
    conv_mod = _load_module("conversation_history", "bolna/helpers/conversation_history.py")
    mark_mod = _load_module("mark_event_meta_data", "bolna/helpers/mark_event_meta_data.py")

    llm_written = (
        "I'm really sorry to hear that. "
        "There's no pressure to sort it out today. "
        "I can check whether we can move the date."
    )
    prosody = infer_caller_prosody("I lost my job last month. I can't pay this week.")
    proc = ProsodyStreamProcessor(prosody)
    segments = proc.feed(llm_written, final=True)

    # Simulate TTS receiving all segments, but caller barges in right after segment 0 plays.
    mark_meta = mark_mod.MarkEventMetaData()
    mark_meta.update_data(
        "m1",
        {
            "type": "agent_response",
            "text_synthesized": segments[0].display_text + " ",
            "sequence_id": 1,
            "turn_id": 1,
            "response_uid": "resp-1",
            "duration": 1.4,
        },
    )
    mark_meta.update_data(
        "m2",
        {
            "type": "agent_response",
            "text_synthesized": " ".join(s.display_text for s in segments[1:] if s.display_text) + " ",
            "sequence_id": 1,
            "turn_id": 1,
            "response_uid": "resp-1",
            "duration": 3.2,
        },
    )
    # Only mark m1 is acked before barge-in clears m2.
    m1_data = mark_meta.fetch_data("m1")
    mark_meta.record_heard_text(m1_data, m1_data["text_synthesized"])
    mark_meta.fetch_cleared_mark_event_data()

    history = conv_mod.ConversationHistory()
    history.append_user("I lost my job last month. I can't pay this week.")
    history.upsert_assistant_for_response("resp-1", strip_prosody_tags(llm_written), turn_id=1)

    heard = (mark_meta.get_heard_text_for_response("resp-1") or "").strip()
    assert heard == "I'm really sorry to hear that."
    history.sync_response_after_interruption("resp-1", heard, lambda _orig, heard_text: heard_text)

    assistant_msgs = [m for m in history.messages if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["content"] == "I'm really sorry to hear that."
    assert "[pause:" not in assistant_msgs[0]["content"]
    assert "speed:" not in assistant_msgs[0]["content"]
