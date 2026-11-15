"""The rep counter that actually runs live: dl_engine._RepCounterFSM.

(counter.py and its old v8 tests describe earlier designs that nothing imports;
the old tests live in tests/prevwork/.)
"""
import pytest

from dl_engine import _HOLD_TARGET, _REP_ANCHORS, _RepCounterFSM, _fsm_timing_for


OPEN, CLOSED = _REP_ANCHORS["squat"]
MID = "sq_descending"
NAMES = [OPEN, MID, CLOSED]


def counter(fps=30.0, **overrides):
    settings = dict(open_dwell_sec=5/30, away_dwell_sec=2/30, cooldown_sec=18/30, away_min_sec=8/30,
                    require_closed=False)
    settings.update(overrides)
    return _RepCounterFSM("squat", NAMES, default_fps=fps, **settings)


def feed(fsm, plan, fps=30.0):
    """plan: (state, seconds) pairs, expanded to frames at `fps`."""
    for state, seconds in plan:
        for _ in range(max(1, round(seconds*fps))):
            fsm.update(state, fps=fps)
    return fsm.reps


REST = (OPEN, .5)
REP = [(MID, .2), (CLOSED, .2), (MID, .2), (OPEN, .7)]


def test_full_excursion_and_return_counts_one_rep():
    assert feed(counter(), [REST] + REP) == 1
    assert feed(counter(), [REST] + REP*3) == 3


def test_nothing_counts_before_a_confirmed_rest():
    # Camera starts mid-movement: the first return to rest only arms the counter.
    assert feed(counter(), [(CLOSED, .3), (MID, .2), (OPEN, .7)]) == 0
    assert feed(counter(), [(CLOSED, .3), (MID, .2), (OPEN, .7)] + REP) == 1


def test_brief_flicker_away_from_rest_is_not_a_rep():
    flicker = [(MID, .1), (OPEN, .5)]                    # 3 frames, below away_min (8 frames)
    assert feed(counter(), [REST] + flicker*4) == 0
    # One misclassified frame is below even the departure dwell.
    assert feed(counter(), [REST, (CLOSED, 1/30), (OPEN, .5)]) == 0


def test_require_closed_demands_the_peak_posture():
    shallow = [(MID, .6), (OPEN, .7)]                    # long enough, but never reaches the bottom
    assert feed(counter(require_closed=False), [REST] + shallow) == 1
    assert feed(counter(require_closed=True), [REST] + shallow) == 0
    assert feed(counter(require_closed=True), [REST] + REP) == 1


def test_cooldown_debounces_a_double_count():
    quick = [(MID, .1), (CLOSED, .1), (MID, .1), (OPEN, .2)]   # second rep returns inside 0.6 s
    assert feed(counter(), [REST] + quick + quick) == 1
    assert feed(counter(cooldown_sec=0.), [REST] + quick + quick) == 2


@pytest.mark.parametrize("fps", [12.0, 15.0, 30.0, 60.0])
def test_same_movement_in_seconds_counts_the_same_at_any_frame_rate(fps):
    fsm = counter(fps=fps)
    assert feed(fsm, [REST] + REP*4, fps=fps) == 4
    flicker = [(MID, .1), (OPEN, .5)]
    assert feed(counter(fps=fps), [REST] + flicker*4, fps=fps) == 0


def test_unknown_vocabulary_disables_counting_without_crashing():
    fsm = _RepCounterFSM("squat", ["a", "b", "c"])
    assert feed(fsm, [("a", .5), ("b", .5), ("a", .5)]) == 0
    assert feed(_RepCounterFSM("squat", None), [REST] + REP) == 0


def test_reset_clears_reps_and_requires_rest_again():
    fsm = counter()
    feed(fsm, [REST] + REP*2)
    fsm.reset()
    assert fsm.reps == 0
    assert feed(fsm, [(MID, .2), (CLOSED, .2), (MID, .2), (OPEN, .7)]) == 0   # not armed yet
    assert feed(fsm, REP) == 1


def test_timed_hold_accumulates_on_the_media_clock_across_a_flicker():
    target = _HOLD_TARGET["plank"]
    fsm = _RepCounterFSM("plank", ["pk_neutral", target])
    t = 0.0
    for state, seconds in ((target, 3.0), ("pk_neutral", .2), (target, 2.0)):
        for _ in range(round(seconds*15)):
            fsm.update(state, now=t)
            t += 1/15
    # 3 s + 2 s of hold; the 0.2 s flicker pauses the timer but does not reset it.
    assert fsm.hold_seconds == pytest.approx(5.0, abs=.2)
    assert fsm.reps == 0


def test_every_configured_exercise_has_usable_timing():
    for exercise in _REP_ANCHORS:
        timing = _fsm_timing_for(exercise)
        assert timing["open_dwell"] > 0 and timing["away_dwell"] > 0 and timing["cooldown"] >= 0
        assert timing["away_min"] > timing["away_dwell"]
