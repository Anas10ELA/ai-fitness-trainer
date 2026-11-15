"""Step-1 correctness fixes: media clock, spike guard recovery, knee-valgus gate.

A file replay must behave identically no matter how fast the machine decodes
it, so every test here drives the components with explicit frame timestamps and
never sleeps.
"""
import math
import sys
import types

import numpy as np
import pytest

from angles import MAX_JUMP_DEG, MAX_SPIKE_FRAMES, _guarded
from counter import COOLDOWN_SECS, RepCounter
from exercises import Exercise, REGISTRY
from feedback import FeedbackEngine, _COOLDOWN, PERSIST_FRAMES, Priority, _knee_valgus


# ── RepCounter ────────────────────────────────────────────────────────────────

def test_hold_seconds_follow_media_time_not_wall_time():
    counter = RepCounter(Exercise.PLANK)
    fps = 30.0
    for frame in range(301):                       # 10 s of video, fed instantly
        counter.update("plank", fps=fps, now=frame / fps)
    # The hold starts once the dwell gate commits the state, a few frames in.
    assert 9.5 < counter.hold_seconds <= 10.0


def test_hold_can_start_at_media_time_zero():
    counter = RepCounter(Exercise.PLANK)
    counter._dwell_candidate, counter._dwell_count = "plank", 10   # already dwelled
    counter.update("plank", fps=30.0, now=0.0)     # 0.0 is a real timestamp
    counter.update("plank", fps=30.0, now=2.0)
    assert counter.hold_seconds == pytest.approx(2.0)


def test_rep_cooldown_uses_media_time():
    counter = RepCounter(Exercise.SQUAT)
    sequence = counter._sequence
    assert sequence, "squat must be a rep-sequence exercise"
    fps, t = 30.0, 0.0

    def feed(state, seconds):
        nonlocal t
        for _ in range(int(round(seconds * fps))):
            counter.update(state, fps=fps, now=t)
            t += 1 / fps

    for state in sequence:
        feed(state, 0.5)
    assert counter.reps == 1
    snapshot = counter.debug_snapshot()
    assert snapshot["locked"] and 0 < snapshot["cooldown_remaining"] <= COOLDOWN_SECS
    feed("neutral", COOLDOWN_SECS + 0.5)           # media time passes, no sleep
    for state in sequence:
        feed(state, 0.5)
    assert counter.reps == 2


def test_wall_clock_remains_the_default():
    counter = RepCounter(Exercise.PLANK)
    for _ in range(20):
        counter.update("plank", fps=30.0)          # no timestamp: live behaviour
    assert 0.0 <= counter.hold_seconds < 1.0


# ── FeedbackEngine ────────────────────────────────────────────────────────────

def _squat_lean_angles():
    back_min = REGISTRY[Exercise.SQUAT].form.get("back_min", 130.0)
    return {"Left Knee": 170.0, "Right Knee": 170.0, "Back": back_min - 30.0}


def test_feedback_message_is_not_suppressed_at_start_of_media_clock():
    message = REGISTRY[Exercise.SQUAT].mistake_messages["lean_forward"]
    engine = FeedbackEngine()
    shown = ""
    for frame in range(PERSIST_FRAMES[Priority.WARNING] + 1):
        shown, _ = engine.evaluate(Exercise.SQUAT, _squat_lean_angles(), "up", None,
                                   now=frame / 30.0)
    assert shown == message                        # media time ~0.1 s, far below cooldown


def test_feedback_cooldown_follows_media_time():
    message = REGISTRY[Exercise.SQUAT].mistake_messages["lean_forward"]
    engine = FeedbackEngine()
    cooldown = _COOLDOWN[Priority.WARNING]
    t = 0.0
    for _ in range(PERSIST_FRAMES[Priority.WARNING] + 1):
        engine.evaluate(Exercise.SQUAT, _squat_lean_angles(), "up", None, now=t)
        t += 1 / 30.0
    first = engine._last_shown[message]
    engine.evaluate(Exercise.SQUAT, _squat_lean_angles(), "up", None, now=first + cooldown / 2)
    assert engine._last_shown[message] == first    # still cooling down
    engine.evaluate(Exercise.SQUAT, _squat_lean_angles(), "up", None, now=first + cooldown + 0.1)
    assert engine._last_shown[message] == pytest.approx(first + cooldown + 0.1)


# ── Spike guard ───────────────────────────────────────────────────────────────

def test_single_frame_spike_is_still_rejected():
    prev = {}
    assert _guarded("knee", 170.0, prev) == 170.0
    assert _guarded("knee", 170.0 - MAX_JUMP_DEG - 20, prev) == 170.0   # glitch held back
    assert _guarded("knee", 168.0, prev) == 168.0
    assert _guarded("knee", 166.0, prev) == 166.0


def test_persistent_jump_is_accepted_instead_of_freezing():
    prev = {}
    _guarded("knee", 170.0, prev)
    outputs = [_guarded("knee", 90.0, prev) for _ in range(MAX_SPIKE_FRAMES + 3)]
    assert outputs[:MAX_SPIKE_FRAMES] == [170.0] * MAX_SPIKE_FRAMES
    assert outputs[MAX_SPIKE_FRAMES:] == [90.0] * 3    # the old code returned 170 forever
    assert _guarded("knee", 95.0, prev) == 95.0


def test_inconsistent_spikes_do_not_add_up_to_an_accepted_value():
    prev = {}
    _guarded("knee", 170.0, prev)
    for value in (90.0, 20.0, 110.0, 30.0, 100.0, 10.0):   # each disagrees with the last
        assert _guarded("knee", value, prev) == 170.0


def test_missing_and_non_finite_angles_stay_zero():
    prev = {"knee": 120.0}
    assert _guarded("knee", 0.0, prev) == 0.0
    assert _guarded("knee", math.nan, prev) == 0.0
    assert prev["knee"] == 120.0


# ── Knee valgus ───────────────────────────────────────────────────────────────

def _front_pose(scale=1.0, knee_inward=0.0, mirror=False):
    """Frontal squat pose in pixels. Knee separation = (1 - knee_inward) * ankle separation."""
    hip_w = 60.0
    kp = np.zeros((17, 2))
    kp[0] = (0, -260)
    kp[5], kp[6] = (70, -200), (-70, -200)                 # shoulders
    kp[11], kp[12] = (hip_w / 2, 0), (-hip_w / 2, 0)       # hips
    kp[15], kp[16] = (60, 200), (-60, 200)                 # ankles
    kp[13] = (60 * (1 - knee_inward), 100)                 # knees
    kp[14] = (-60 * (1 - knee_inward), 100)
    if mirror:                                             # athlete faces away
        kp[:, 0] *= -1
    return kp * scale + np.array([640.0, 400.0])


@pytest.mark.parametrize("scale", [0.5, 1.0, 3.0])
@pytest.mark.parametrize("mirror", [False, True])
def test_valgus_is_scale_and_facing_invariant(scale, mirror):
    assert not _knee_valgus(_front_pose(scale, 0.0, mirror), 0.60)
    assert not _knee_valgus(_front_pose(scale, 0.15, mirror), 0.60)
    assert _knee_valgus(_front_pose(scale, 0.5, mirror), 0.60)


def test_knees_out_is_not_reported_as_valgus():
    assert not _knee_valgus(_front_pose(1.0, -0.5), 0.60)


def test_valgus_abstains_from_the_side_and_on_missing_joints():
    side = _front_pose(1.0, 0.5)
    side[[5, 6], 0] = (640.0, 645.0)                       # shoulders overlap: side view
    assert not _knee_valgus(side, 0.60)
    missing = _front_pose(1.0, 0.5)
    missing[13] = 0.0
    assert not _knee_valgus(missing, 0.60)
    assert not _knee_valgus(None, 0.60)
    narrow = _front_pose(1.0, 0.5)
    narrow[[15, 16], 0] = (645.0, 635.0)                   # feet together: ratio unstable
    assert not _knee_valgus(narrow, 0.60)


def test_squat_knee_cave_cue_is_reachable_and_non_blocking():
    message = REGISTRY[Exercise.SQUAT].mistake_messages["knees_cave"]
    engine = FeedbackEngine()
    angles = {"Left Knee": 90.0, "Right Knee": 90.0, "Back": 170.0, "Left Hip": 90.0}
    shown, blocked = "", True
    for frame in range(PERSIST_FRAMES[Priority.WARNING] + 1):
        shown, blocked = engine.evaluate(Exercise.SQUAT, angles, "down",
                                         _front_pose(1.0, 0.5), now=frame / 30.0)
    assert shown == message and blocked is False


# ── DLEngine FSM (needs torch; skipped where it is not installed) ─────────────

def _fsm(exercise):
    pytest.importorskip("torch")
    from dl_engine import _RepCounterFSM
    return _RepCounterFSM(exercise, state_names=["pk_neutral", "pk_hold"])


def test_engine_hold_follows_media_time():
    fsm = _fsm("plank")
    target = fsm._hold_tgt
    for frame in range(151):                               # 5 s at 30 fps, fed instantly
        fsm.update(target, fps=500.0, now=frame / 30.0)
    assert fsm.hold_seconds == pytest.approx(5.0)
    assert fsm._fps == pytest.approx(30.0, rel=0.05)       # cadence from timestamps


def test_engine_hold_survives_tracker_dropout_on_media_clock():
    fsm = _fsm("plank")
    target = fsm._hold_tgt
    for frame in range(61):
        fsm.update(target, now=frame / 30.0)               # 2 s held
    fsm._reset_dynamic(keep_hold=True)                     # tracker dropout
    for frame in range(151, 212):
        fsm.update(target, now=frame / 30.0)               # 3 s gap, then 2 s more
    assert fsm.hold_seconds == pytest.approx(4.0)          # the gap is not counted
