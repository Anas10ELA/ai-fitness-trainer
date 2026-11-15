"""Live push-up form: counting with the validated segmenter, per-rep verdicts."""
import json

import numpy as np
import pytest

from live_form import CUES, LiveFormCoach

from tests.test_form_norms import body, norms_from

FPS = 15


TOP = 172.     # plank elbow angle

# Lockout is the P95 elbow angle WITHIN a rep's frames (the top rest is outside the
# rep), so it sits well below the plank angle: ~153 deg here, median 150 in the real
# Mendeley norms. The fixture uses values on that definition.
GOOD = {'a': [(75, 152, .01), (78, 154, .02), (72, 151, .0)],
        'b': [(80, 150, .015), (77, 155, .005), (74, 153, .02)],
        'c': [(70, 151, .01), (79, 153, .0), (76, 152, .012)]}


def norms_file(tmp_path):
    path = tmp_path/'live_norms.json'
    path.write_text(json.dumps(norms_from(GOOD)))
    return path


def stream(reps, *, rest=10, n=20):
    """(elbow, sag) per frame: plank rest, then each (depth, sag) rep, plank rest between."""
    frames = [(TOP, 0.01)] * rest
    for depth, sag in reps:
        down = np.linspace(TOP, depth, n // 2)
        frames += [(e, sag) for e in np.r_[down, down[::-1]]] + [(TOP, 0.01)] * rest
    return frames


def feed(coach, frames, *, front=False, start=0):
    verdicts = []
    for i, (elbow, sag) in enumerate(frames, start):
        kp, scores = body(T=1, sag=sag, elbow_deg=elbow)
        kp, scores = kp[0], scores[0]
        if front:
            kp[5], kp[6] = [200., 200.], [300., 200.]
            kp[11], kp[12] = [220., 260.], [280., 260.]          # hips above the planted hands (y 320)
        before = coach.verdict
        v = coach.observe(i / FPS, kp, scores)
        if v is not before:
            verdicts.append(v)
    return verdicts


def test_only_pushups_with_installed_norms_are_judged(tmp_path):
    assert not LiveFormCoach('squat').enabled
    assert not LiveFormCoach('pushup', norms_path=tmp_path/'absent.json').enabled
    assert LiveFormCoach('pushup', norms_path=norms_file(tmp_path)).enabled


def test_counts_reps_and_names_the_failing_one(tmp_path):
    coach = LiveFormCoach('pushup', norms_path=norms_file(tmp_path), segment_every=1)
    verdicts = feed(coach, stream([(76., .01), (125., .01), (76., .12), (76., .01)]))
    assert coach.reps == 4
    assert [v.rep for v in verdicts] == [1, 2, 3, 4]
    assert [v.issues for v in verdicts] == [[], ['depth'], ['hip_sag'], []]
    assert verdicts[0].message == 'Good form (rep 1)' and verdicts[1].message == CUES['depth']
    assert verdicts[1].joint_codes == {'elbow': 2, 'hip': 0}
    assert verdicts[2].joint_codes == {'elbow': 0, 'hip': 2}
    assert verdicts[0].side == 'left'


def test_verdict_arrives_after_the_rep_not_during_it(tmp_path):
    coach = LiveFormCoach('pushup', norms_path=norms_file(tmp_path), segment_every=1)
    frames = stream([(76., .01)], rest=10)
    mid = feed(coach, frames[:20])                          # still on the way down / at the bottom
    assert mid == [] and coach.reps == 0
    feed(coach, frames[20:], start=20)                       # the clock continues
    assert coach.reps == 1


def test_front_view_is_refused_and_reset_clears(tmp_path):
    coach = LiveFormCoach('pushup', norms_path=norms_file(tmp_path), segment_every=1)
    verdicts = feed(coach, stream([(76., .01)]), front=True)
    assert verdicts and verdicts[-1].status == 'view_not_side' and 'side-on' in verdicts[-1].message
    coach.reset()
    assert coach.reps == 0 and coach.verdict.status == 'waiting'


def test_throttled_segmentation_counts_the_same(tmp_path):
    every = LiveFormCoach('pushup', norms_path=norms_file(tmp_path), segment_every=1)
    fifth = LiveFormCoach('pushup', norms_path=norms_file(tmp_path), segment_every=5)
    frames = stream([(76., .01)] * 5)
    feed(every, frames); feed(fifth, frames)
    assert every.reps == fifth.reps == 5


def test_caller_counter_mode_still_works(tmp_path):
    coach = LiveFormCoach('pushup', norms_path=norms_file(tmp_path), count_reps=False)
    frames = stream([(125., .01)], rest=10)
    reps = 0
    for i, (elbow, sag) in enumerate(frames):
        kp, scores = body(T=1, sag=sag, elbow_deg=elbow)
        if i == len(frames) - 5:
            reps = 1                                        # the caller's counter completes the rep
        v = coach.observe(i / FPS, kp[0], scores[0], reps)
    assert v.rep == 1 and v.issues == ['depth']



def test_arm_curls_while_standing_are_not_counted(tmp_path):
    """Reported in live use: every arm movement was counted as a push-up."""
    from tests.test_pushup_phases import curve, pose_from_elbow
    coach = LiveFormCoach('pushup', norms_path=norms_file(tmp_path), segment_every=1)
    theta = curve(5)
    kp, scores = pose_from_elbow(theta, planted=False)               # shoulder still, forearm moving
    for i in range(len(theta)):
        coach.observe(i / FPS, kp[i], scores[i])
    assert coach.reps == 0
    planted, scores = pose_from_elbow(theta)                          # the same elbow angles, hands on the floor
    coach.reset()
    for i in range(len(theta)):
        coach.observe(i / FPS, planted[i], scores[i])
    assert coach.reps == 5
