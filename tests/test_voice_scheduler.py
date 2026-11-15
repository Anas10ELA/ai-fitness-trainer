"""Live voice scheduling: no overlap, no stale advice, counts never fight corrections."""
import sys

import pytest

from voice_scheduler import (Cue, CueKind, CueScheduler, LiveVoiceCoach, SapiSpeaker,
                             estimate_seconds, spoken_text)


class FakeSpeaker:
    def __init__(self):
        self.said, self.closed = [], False

    def say(self, text, *, interrupt=False):
        self.said.append((text, interrupt))

    def close(self):
        self.closed = True


def test_screen_message_becomes_speakable():
    assert spoken_text("⚠ Go deeper — aim for 90° at the knee") == "Go deeper , aim for 90 degrees at the knee"
    assert spoken_text("✓") == "" and spoken_text("  two\nlines ") == "two lines"
    assert estimate_seconds("one two three four five") == pytest.approx(5/2.6 + .3)


def test_one_voice_at_a_time_and_silence_gap():
    s = CueScheduler()
    s.offer(CueKind.COUNT, "1", 0.0)
    assert s.next(0.0, at_rest=True).text == "1"
    s.offer(CueKind.HOLD, "10 seconds", 0.1)
    assert s.next(0.2, at_rest=True) is None            # "1" is still being spoken
    busy = estimate_seconds("1")
    assert s.next(busy + .1, at_rest=True) is None      # inside the silence gap
    assert s.next(busy + .4, at_rest=True).text == "10 seconds"


def test_stale_cues_are_dropped_not_spoken_late():
    s = CueScheduler()
    s.offer(CueKind.COUNT, "4", 0.0)
    s.block(0.0, 2.0)
    assert s.next(2.5, at_rest=True) is None and s.dropped["expired"] == 1
    s.offer(CueKind.FORM, "Go deeper", 3.0)
    assert s.next(9.5, at_rest=True) is None and s.dropped["expired"] == 2


def test_form_cue_waits_for_a_rest_window():
    s = CueScheduler()
    s.offer(CueKind.FORM, "Chest up", 0.0)
    assert s.next(0.5, at_rest=False) is None and s.has_pending(CueKind.FORM)
    cue = s.next(1.0, at_rest=True)
    assert cue.text == "Chest up" and not cue.interrupt


def test_only_safety_interrupts_and_it_goes_first():
    s = CueScheduler()
    s.offer(CueKind.FORM, "A long correction that takes a while to say", 0.0)
    assert s.next(0.0, at_rest=True) is not None
    s.offer(CueKind.COUNT, "2", 0.2)
    s.offer(CueKind.SAFETY, "Knees caving in", 0.3)
    cue = s.next(0.4, at_rest=False)                    # mid-effort, mid-speech
    assert cue.kind == CueKind.SAFETY and cue.interrupt
    quiet = CueScheduler()
    quiet.offer(CueKind.SAFETY, "Stop", 5.0)
    assert not quiet.next(5.0, at_rest=False).interrupt # nothing to interrupt


def test_newest_count_replaces_older_and_messages_do_not_repeat():
    s = CueScheduler()
    s.block(0.0, 0.5)
    s.offer(CueKind.COUNT, "3", 0.0)
    s.offer(CueKind.COUNT, "4", 0.4)
    assert s.next(1.0, at_rest=True).text == "4" and s.dropped["superseded"] == 1
    assert s.offer(CueKind.FORM, "Chest up", 2.0)
    assert not s.offer(CueKind.FORM, "Chest up", 2.1)   # already waiting
    assert s.next(2.5, at_rest=True).text == "Chest up"
    assert not s.offer(CueKind.FORM, "Chest up", 8.0)   # said 5.5 s ago
    assert s.offer(CueKind.FORM, "Chest up", 13.0)


def test_form_cues_are_rate_limited_per_minute():
    s = CueScheduler()
    spoken = 0
    for i in range(10):
        s.offer(CueKind.FORM, f"Correction number {i}", i*4.0)
        spoken += s.next(i*4.0 + .1, at_rest=True) is not None
    assert spoken == 6 and s.dropped["rate_limit"] == 4


def coach():
    speaker = FakeSpeaker()
    return LiveVoiceCoach(speaker), speaker


def run(c, frames):
    return [c.observe(t, reps=reps, form_msg=msg, rep_blocked=blocked) for t, reps, msg, blocked in frames]


def test_counts_are_spoken_once_per_rep():
    c, speaker = coach()
    frames = [(t/10, 0 if t < 10 else 1 if t < 30 else 2, "✓ Good form", False) for t in range(50)]
    run(c, frames)
    assert [text for text, _ in speaker.said] == ["1", "2"]


def test_correction_replaces_the_count_and_waits_for_the_rep_to_finish():
    c, speaker = coach()
    frames = [(0.0, 0, "✓ Good form", False)]
    frames += [(.5 + i/10, 0, "⚠ Go deeper — aim for 90° at the knee", False) for i in range(8)]   # mid-rep
    frames += [(1.4 + i/10, 1, "✓ Good form", False) for i in range(15)]                           # rep done
    cues = run(c, frames)
    said = [text for text, _ in speaker.said]
    assert said == ["Go deeper , aim for 90 degrees at the knee"]      # no "1" on top of it
    first = next(i for i, cue in enumerate(cues) if cue is not None)
    assert frames[first][1] == 1, "The correction must start only after the rep completed"


def test_blocking_issue_is_spoken_immediately_as_safety():
    c, speaker = coach()
    run(c, [(0.0, 0, "", False), (1.0, 0, "⚠ Knees caving in — drive them out!", True)])
    assert speaker.said == [("Knees caving in , drive them out!", False)]
    assert c.spoken[0].kind == CueKind.SAFETY


def test_paused_athlete_hears_a_waiting_correction():
    c, speaker = coach()
    run(c, [(0.0, 0, "", False), (1.0, 0, "⚠ Chest up", False), (1.5, 0, "⚠ Chest up", False)])
    assert speaker.said == []                            # 1.5 s since start: not yet idle
    run(c, [(2.6, 0, "⚠ Chest up", False)])
    assert speaker.said == [("Chest up", False)]


def test_setup_instructions_block_cues_and_reset_clears_state():
    c, speaker = coach()
    c.reset(0.0, instruction_text="word " * 26)          # about 10.3 s of instructions
    run(c, [(1.0, 0, "", False), (2.0, 1, "", False), (5.0, 2, "", False)])
    assert speaker.said == []                            # both counts expired under the instructions
    run(c, [(11.0, 3, "", False)])
    assert speaker.said == [("3", False)]
    c.reset(20.0)
    run(c, [(20.1, 0, "", False)])                       # count went back to zero: nothing to say
    assert len(speaker.said) == 1


def test_timed_hold_announces_every_ten_seconds():
    c, speaker = coach()
    for t in range(0, 26):
        c.observe(float(t), reps=0, form_msg="", rep_blocked=False, is_timed=True, hold_seconds=float(t))
    assert [text for text, _ in speaker.said] == ["10 seconds", "20 seconds"]


def test_disabled_coach_never_touches_the_speaker_and_close_is_safe():
    speaker = FakeSpeaker()
    c = LiveVoiceCoach(speaker, enabled=False)
    c.observe(0.0, reps=0, form_msg="", rep_blocked=False)
    c.observe(1.0, reps=1, form_msg="", rep_blocked=False)
    c.close()
    assert speaker.said == [] and not speaker.closed and len(c.spoken) == 1
    enabled, live = coach()
    enabled.close()
    assert live.closed


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Speech only")
def test_speech_process_starts_and_closes_without_speaking():
    speaker = SapiSpeaker()
    assert speaker.available
    speaker.say("")                                      # empty lines are ignored by the process
    speaker.close()
    assert not speaker.available
    speaker.say("ignored after close")                   # must not raise
