"""Tracking quality: impossible arm / body jumps make a push-up count and verdict unreliable."""
import numpy as np

from offline_analysis.tracking_quality import MESSAGE, tracking_quality
from tests.test_form_norms import body, norms_file, rep_frames, write_review

FPS = 15


def clip(frames):
    kp, scores = [], []
    for elbow, sag in frames:
        k, s = body(T=1, sag=sag, elbow_deg=elbow)
        kp.append(k[0]); scores.append(s[0])
    return np.stack(kp), np.stack(scores), np.arange(len(frames)) / FPS


def test_smooth_pushups_are_reliable():
    kp, sc, t = clip(rep_frames(76, .01) * 3)
    q = tracking_quality(kp, sc, t, 'left')
    assert q['status'] == 'ok' and q['reasons'] == [] and q['bad_steps'] == 0


def test_elbow_dropping_for_two_frames_is_impossible():
    frames = rep_frames(76, .01) * 3
    frames[5] = frames[6] = (40., .01)                       # 160 -> 40 deg in 1/15 s, as in clip 003
    kp, sc, t = clip(frames)
    q = tracking_quality(kp, sc, t, 'left')
    # (the planted-hands fixture moves the whole body with the elbow, so a body jump may be reported too)
    assert q['status'] == 'unreliable' and 'elbow_angle_jumps' in q['reasons']
    assert q['message'] == MESSAGE and round(5 / FPS, 2) in q['bad_times_sec']


def test_body_jumping_to_another_place_is_impossible():
    kp, sc, t = clip(rep_frames(76, .01) * 3)
    kp[10:12] += 300.                                       # the tracked body jumps by more than a torso
    q = tracking_quality(kp, sc, t, 'left')
    assert q['status'] == 'unreliable' and q['reasons'] == ['body_jumps_between_frames']


def test_a_gap_in_time_is_not_motion():
    kp, sc, t = clip(rep_frames(76, .01) * 3)
    t = t.copy()
    t[30:] += 5.                                            # 5 s without pose, then the athlete moved
    kp[30:] += 300.
    assert tracking_quality(kp, sc, t, 'left')['status'] == 'ok'


def test_too_short_or_hidden_is_not_judged():
    kp, sc, t = clip(rep_frames(76, .01)[:5])
    assert tracking_quality(kp, sc, t, 'left')['status'] == 'not_enough_data'


def test_upload_report_flags_the_count_and_refuses_form(tmp_path):
    from offline_analysis.form_norms import assess_report
    from offline_analysis.tracking_quality import apply_to_report
    frames = rep_frames(76, .01) * 3
    frames[25] = frames[26] = (40., .01)
    write_review(tmp_path, frames)
    reps = [dict(number=i + 1, start_sec=i * 20 / 15, end_sec=(i * 20 + 19) / 15) for i in range(3)]
    report = apply_to_report(dict(exercise='pushup', reps=reps, arm='left', summary='3 complete movement cycles.',
                                  warnings=[]), tmp_path)
    assert report['tracking_quality']['status'] == 'unreliable'
    assert report['summary'].startswith('Count may be wrong') and MESSAGE in report['warnings']
    report = assess_report(report, tmp_path, norms_path=norms_file(tmp_path))
    assert report['form_check']['status'] == 'tracking_unreliable'
    assert all('form_check' not in r for r in report['reps'])

    write_review(tmp_path, rep_frames(76, .01) * 3)          # clean tracking: judged as before
    clean = apply_to_report(dict(exercise='pushup', reps=reps, arm='left', summary='', warnings=[]), tmp_path)
    assert clean['tracking_quality']['status'] == 'ok' and clean['warnings'] == []
    assert assess_report(clean, tmp_path, norms_path=norms_file(tmp_path))['form_check']['status'] == 'assessed'


def test_live_rep_with_a_jump_is_not_judged(tmp_path):
    from live_form import LiveFormCoach
    from tests.test_live_form import norms_file as live_norms, stream
    frames = stream([(76., .01), (76., .01)])
    jump = {47, 48}                       # inside the second rep: the tracked body jumps to someone else
    coach = LiveFormCoach('pushup', norms_path=live_norms(tmp_path), segment_every=1)
    verdicts = []
    for i, (elbow, sag) in enumerate(frames):
        kp, sc = body(T=1, sag=sag, elbow_deg=elbow)
        if i in jump:
            kp = kp + 300.
        before = coach.verdict
        if coach.observe(i / FPS, kp[0], sc[0]) is not before:
            verdicts.append(coach.verdict)
    assert [v.status for v in verdicts][:2] == ['within_correct_range', 'tracking_unreliable']
    assert 'tracking unstable' in verdicts[1].message and verdicts[1].rep == 2
