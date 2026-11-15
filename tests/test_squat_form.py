"""Squat phases from hip height, and squat form measurements per view."""
import numpy as np
import pytest

from offline_analysis.segmentation import segment_repetitions
from offline_analysis.squat_form import (SQUAT_CHECKS, VIEW_CHECKS, checks_for, hip_height, rep_features,
                                         squat_phases, view_of)

FPS = 15
THIGH = SHIN = 100.


def side_frame(knee_deg, lean_deg=10., facing=1.):
    """Side view, ankle fixed. Shin and thigh make `knee_deg`; torso tilts `lean_deg` from vertical."""
    kp = np.zeros((17, 2))
    ankle = np.array([300., 500.])
    shin_dir = np.radians(80.)                                  # shin leans forward 10 deg
    knee = ankle + SHIN * np.array([facing * np.cos(shin_dir), -np.sin(shin_dir)])
    back = np.radians(180. - knee_deg)                          # bend at the knee
    thigh_dir = shin_dir + back
    hip = knee + THIGH * np.array([facing * np.cos(thigh_dir), -np.sin(thigh_dir)])
    lean = np.radians(lean_deg)
    shoulder = hip + 120. * np.array([facing * np.sin(lean), -np.cos(lean)])
    for near, far, point in ((5, 6, shoulder), (11, 12, hip), (13, 14, knee), (15, 16, ankle)):
        kp[near], kp[far] = point, point + [2., 1.]
    kp[[7, 8]] = shoulder + [10., 50.]
    kp[[9, 10]] = shoulder + [30., 60.]
    kp[0:5] = shoulder + [0., -30.]
    return kp


def front_frame(depth, valgus=0.):
    """Front view: hips 60 px wide, ankles under the hips, knees pulled `valgus` x hip width inward."""
    kp = np.zeros((17, 2))
    hip_y = 300. + depth
    for hip, knee, ankle, x in ((11, 13, 15, 270.), (12, 14, 16, 330.)):
        inward = 1. if x < 300 else -1.
        kp[hip] = [x, hip_y]
        kp[ankle] = [x, 500.]
        kp[knee] = [x + inward * valgus * 60., (hip_y + 500.) / 2]
    kp[5], kp[6] = [250., hip_y - 120.], [350., hip_y - 120.]
    kp[[7, 9]], kp[[8, 10]] = [240., hip_y - 60.], [360., hip_y - 60.]
    kp[0:5] = [300., hip_y - 160.]
    return kp


def clip(frames):
    kp = np.array(frames)
    scores = np.full(kp.shape[:2], .9)
    scores[:, [6, 8, 10, 12, 14, 16]] = .6                     # far side less confident (side view)
    return kp, scores


def squat_curve(reps, low=80., high=172., n_down=10, hold=3, n_rest=12):
    angles = [high] * n_rest
    for _ in range(reps):
        down = list(np.linspace(high, low, n_down))
        angles += down + [low] * hold + down[::-1] + [high] * n_rest
    return angles


def test_hip_height_drops_when_squatting_in_both_views():
    # Torso scale needs at least 5 samples; one frame alone gives NaN on purpose.
    assert np.isnan(hip_height(*clip([side_frame(172.)]))).all()
    standing, deep = clip([side_frame(172.)] * 5), clip([side_frame(80.)] * 5)
    assert hip_height(*standing)[0] > hip_height(*deep)[0] + 40
    up, down = clip([front_frame(0.)] * 5), clip([front_frame(90.)] * 5)
    assert hip_height(*up)[0] > hip_height(*down)[0] + 40


@pytest.mark.parametrize('frame', ['side', 'front'])
def test_squat_phases_count_reps_in_either_view(frame):
    if frame == 'side':
        frames = [side_frame(a) for a in squat_curve(3)]
    else:
        frames = [front_frame(d) for d in (172. - np.array(squat_curve(3)))]
    kp, scores = clip(frames)
    t = np.arange(len(kp)) / FPS
    segments = np.zeros(len(kp), dtype=np.int64)
    states = squat_phases(kp, scores, t, segments)['states']
    reps, _ = segment_repetitions(t, states, segments)
    assert len(reps) == 3


def test_side_features_read_depth_lockout_and_lean():
    angles = squat_curve(1, low=85.)
    kp, scores = clip([side_frame(a, lean_deg=10. + 30. * (172. - a) / 87.) for a in angles])
    f = rep_features(kp, scores, np.arange(len(kp)), 'side', 'left')
    assert f['depth'] == pytest.approx(85., abs=1.)
    assert f['lockout'] == pytest.approx(172., abs=1.)
    assert f['forward_lean'] == pytest.approx(40., abs=1.5)
    assert 'knee_valgus' not in f
    mirrored = kp.copy()
    mirrored[..., 0] = 1000 - mirrored[..., 0]
    g = rep_features(mirrored, scores, np.arange(len(kp)), 'side', 'left')
    assert g['depth'] == pytest.approx(f['depth']) and g['forward_lean'] == pytest.approx(f['forward_lean'])


def test_front_valgus_is_zero_on_track_and_positive_when_knees_cave():
    straight = clip([front_frame(d) for d in np.linspace(0, 90, 20)])
    caving = clip([front_frame(d, valgus=.25 * d / 90) for d in np.linspace(0, 90, 20)])
    outward = clip([front_frame(d, valgus=-.2) for d in np.linspace(0, 90, 20)])
    rows = np.arange(20)
    assert rep_features(*straight, rows, 'front', 'left')['knee_valgus'] == pytest.approx(0., abs=1e-9)
    assert rep_features(*caving, rows, 'front', 'left')['knee_valgus'] == pytest.approx(.25, abs=.03)
    assert rep_features(*outward, rows, 'front', 'left')['knee_valgus'] < 0      # knees out is not valgus
    kp, scores = caving
    scores[:, 13] = 0.                                                             # one knee hidden
    assert rep_features(kp, scores, rows, 'front', 'left')['knee_valgus'] == pytest.approx(.25, abs=.03)
    scores[:, 14] = 0.
    assert rep_features(kp, scores, rows, 'front', 'left')['knee_valgus'] is None


def test_view_mapping_and_check_sets():
    assert view_of(.1) == 'side' and view_of(1.5) == 'front' and view_of(None) is None
    assert view_of(.6) is None and view_of(.73) is None                            # diagonal range: refused
    assert set(checks_for('side')) == {'depth', 'lockout', 'forward_lean'}
    assert set(checks_for('front')) == {'knee_valgus'}
    # heel_lift needs foot keypoints; it joins a view's default set only after passing evaluation.
    assert set(SQUAT_CHECKS) == set(VIEW_CHECKS['side']) | set(VIEW_CHECKS['front']) | {'heel_lift'}


# ---- Report integration: view routing, verdicts, colouring --------------

import json


def norms_file(tmp_path, view, rows):
    from offline_analysis.form_norms import build_norms
    from offline_analysis.squat_form import checks_for
    norms = build_norms(rows, dict(clips=['test'], subjects=['a', 'b', 'c']), view=view,
                        checks=checks_for(view), exercise='squat')
    norms['evaluation'] = dict(confusion=dict(bad_flagged=1, bad_passed=0, good_passed=1, good_flagged=0))
    path = tmp_path/f'squat_{view}.json'
    path.write_text(json.dumps(norms))
    return path


def save(folder, frames):
    kp = np.array(frames, dtype=np.float32)
    scores = np.full(kp.shape[:2], .9, dtype=np.float32)
    scores[:, [6, 8, 10, 12, 14, 16]] = .6
    np.savez(folder/'pose.npz', keypoints=kp, scores=scores, frame_ids=np.arange(len(kp)),
             track_ids=np.zeros(len(kp), int))


def reps_of(n, length):
    return [dict(number=i + 1, start_sec=i * length / FPS, end_sec=(i * length + length - 1) / FPS) for i in range(n)]


def one_rep(low, lean_top, n=30):
    down = np.linspace(172., low, n // 2)
    angles = np.r_[down, down[::-1]]
    return [side_frame(a, lean_deg=10. + (lean_top - 10.) * (172. - a) / (172. - low)) for a in angles]


def test_side_view_squat_is_judged_on_depth_lockout_and_lean(tmp_path):
    from offline_analysis.form_norms import assess_report, write_form_overlay
    good = [dict(subject=s, depth=85. + d, lockout=172. + d / 2, forward_lean=30. + d)
            for s in 'abc' for d in (-3., 0., 3.)]
    path = norms_file(tmp_path, 'side', good)
    save(tmp_path, one_rep(85., 30.) + one_rep(130., 30.) + one_rep(85., 60.))
    report = assess_report(dict(exercise='squat', reps=reps_of(3, 30)), tmp_path, norms_path={'side': path},
                           enabled={'pushup', 'squat'})
    check = report['form_check']
    assert check['status'] == 'assessed' and check['view'] == 'side'
    assert [r['form_check']['issues'] for r in report['reps']] == [[], ['depth'], ['forward_lean']]
    assert report['reps'][1]['form_check']['issue_labels'] == ['not deep enough']
    assert check['issue_labels'] == {'depth': 'not deep enough', 'forward_lean': 'excessive forward lean'}
    assert check['joints'] == {'depth': [[13, 11, 15]], 'lockout': [[13, 11, 15]], 'forward_lean': [[11, 5, 13]]}
    assert write_form_overlay(report, tmp_path, tmp_path/'bands.npz')
    with np.load(tmp_path/'bands.npz') as saved:
        assert list(saved['channels']) == ['depth', 'lockout', 'forward_lean']
        assert 'side view' in str(saved['legend_note'])


def test_front_view_squat_is_judged_on_knee_tracking_only(tmp_path):
    from offline_analysis.form_norms import assess_report
    path = norms_file(tmp_path, 'front', [dict(subject=s, knee_valgus=v) for s in 'abc' for v in (.0, .02, .04)])
    frames = []
    for valgus in (0., .3):
        for d in np.r_[np.linspace(0, 90, 15), np.linspace(90, 0, 15)]:
            f = front_frame(d, valgus=valgus * d / 90)
            f[5], f[6] = f[5] - [20., 0.], f[6] + [20., 0.]     # clearly front-on shoulders
            frames.append(f)
    save(tmp_path, frames)
    report = assess_report(dict(exercise='squat', reps=reps_of(2, 30)), tmp_path, norms_path={'front': path},
                           enabled={'pushup', 'squat'})
    check = report['form_check']
    assert check['status'] == 'assessed' and check['view'] == 'front'
    assert [r['form_check']['issues'] for r in report['reps']] == [[], ['knee_valgus']]
    assert [c['check'] for c in report['reps'][0]['form_check']['checks']] == ['knee_valgus']
    assert check['joints'] == {'knee_valgus': [[13, 11, 15], [14, 12, 16]]}
    assert 'Knees caving in' in report['reps'][1]['form_check']['checks'][0]['message']


def test_diagonal_squat_and_missing_front_norms_are_refused(tmp_path):
    from offline_analysis.form_norms import assess_report
    frames = []
    for d in np.linspace(0, 90, 30):
        f = front_frame(d)
        f[5], f[6] = f[5] + [15., 0.], f[6] - [15., 0.]       # shoulders 70 px / torso 120: between the views
        frames.append(f)
    save(tmp_path, frames)
    diagonal = assess_report(dict(exercise='squat', reps=reps_of(1, 30)), tmp_path, norms_path={},
                              enabled={'pushup', 'squat'})
    assert diagonal['form_check']['status'] == 'view_not_supported'
    assert 'diagonal' in diagonal['form_check']['message']
    frames = [front_frame(d) for d in np.linspace(0, 90, 30)]
    for f in frames:
        f[5], f[6] = f[5] - [20., 0.], f[6] + [20., 0.]
    save(tmp_path, frames)
    missing = assess_report(dict(exercise='squat', reps=reps_of(1, 30)), tmp_path,
                            norms_path={'front': tmp_path/'absent.json'}, enabled={'pushup', 'squat'})
    assert missing['form_check']['status'] == 'no_reference_data' and missing['form_check']['view'] == 'front'


def test_squat_form_is_reported_as_not_validated_by_default(tmp_path):
    """The squat checks failed their evaluation, so the app must not show a verdict."""
    from offline_analysis.form_norms import assess_report
    save(tmp_path, one_rep(85., 30.))
    report = assess_report(dict(exercise='squat', reps=reps_of(1, 30)), tmp_path)
    check = report['form_check']
    assert check['status'] == 'not_validated' and 'heel-lift check' in check['message']
    assert check['evaluation']['heel_lift']['bad_flagged'] == 2          # re-run 2026-11-13 on the fixed poses
    assert check['evaluation']['front']['bad_flagged'] == 0
    assert 'form_check' not in report['reps'][0]

# ---- Heel lift from Halpe-26 foot keypoints -------------------------------

def feet_clip(pitches_deg, *, facing=1., side='left'):
    """Halpe-26 frames whose `side` foot has the given heel->toe pitch (+ = heel up)."""
    from offline_analysis.squat_form import FOOT
    T = len(pitches_deg)
    kp = np.zeros((T, 26, 2))
    scores = np.full((T, 26), .9)
    heel, toe = FOOT[side]['heel'], FOOT[side]['toe']
    for i, a in enumerate(np.radians(pitches_deg)):
        kp[i, heel] = [300., 500.]
        kp[i, toe] = [300. + facing * 60. * np.cos(a), 500. + 60. * np.sin(a)]
    return dict(keypoints=kp, scores=scores, frame_ids=np.arange(T))


@pytest.mark.parametrize('facing', [1., -1.])
def test_foot_pitch_is_positive_when_the_heel_rises_in_either_direction(facing):
    from offline_analysis.squat_form import foot_pitch
    feet = feet_clip([0., 10., 25., -5.], facing=facing)
    assert foot_pitch(feet['keypoints'], feet['scores'], 'left') == pytest.approx([0., 10., 25., -5.], abs=1e-9)


def test_heel_lift_uses_only_the_reps_frames_and_needs_visibility():
    from offline_analysis.squat_form import heel_lift
    pitches = [0.] * 20 + list(np.linspace(0, 30, 20)) + [0.] * 20
    feet = feet_clip(pitches)
    assert heel_lift(feet, np.arange(0, 20), 'left') == pytest.approx(0.)
    assert heel_lift(feet, np.arange(20, 40), 'left') == pytest.approx(np.percentile(np.linspace(0, 30, 20), 95))
    feet['scores'][25:40, 24] = 0.                                   # heel hidden for most of the rep
    assert heel_lift(feet, np.arange(20, 40), 'left') is None
    assert heel_lift(feet, np.arange(100, 120), 'left') is None      # frames not in the file
