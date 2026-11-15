"""Push-up form checks: geometry, norms and per-rep verdicts."""
import json

import numpy as np
import pytest

from offline_analysis.form_norms import (CHECKS, POLICY, build_norms, check_rep, near_side, rep_features,
                                         shoulder_ratio, signed_hip_offset)


def body(T=20, *, facing='left', sag=0., elbow_deg=160., far_score=.5):
    """Side-view push-up frame: shoulder-ankle line horizontal, hip offset by `sag` x body length.

    facing='left': head on the left. The near (camera) side is the left body side.
    """
    kp = np.zeros((T, 17, 2))
    length = 300.
    direction = 1. if facing == 'left' else -1.
    shoulder = np.array([300. - direction * length / 2, 200.])
    ankle = shoulder + [direction * length, 0.]
    hip = shoulder + [direction * length * .45, sag * length]          # +y = toward the floor
    knee = hip + (ankle - hip) / 2
    theta = np.radians(elbow_deg)
    elbow = shoulder + [0., 60.]
    wrist = elbow + 60 * np.array([direction * np.sin(np.pi - theta), np.cos(np.pi - theta)])
    for near, far, point in ((5, 6, shoulder), (7, 8, elbow), (9, 10, wrist),
                             (11, 12, hip), (13, 14, knee), (15, 16, ankle)):
        kp[:, near] = point
        kp[:, far] = point + [3., 2.]
    kp[:, :5] = shoulder - [direction * 40., 10.]
    kp += np.array([300. - direction * 140., 320.]) - wrist     # hands planted, the body moves
    scores = np.full((T, 17), .9)
    scores[:, [6, 8, 10, 12, 14, 16]] = far_score
    return kp, scores


def ok_mask(kp, scores):
    return np.isfinite(kp).all(axis=2) & np.any(kp != 0, axis=2) & (scores >= POLICY.min_pose_score)


@pytest.mark.parametrize('facing', ['left', 'right'])
def test_hip_offset_sign_separates_sag_from_pike_in_both_directions(facing):
    for sag, sign in ((.1, 1), (-.08, -1), (0., 0)):
        kp, scores = body(facing=facing, sag=sag)
        offset = signed_hip_offset(kp, ok_mask(kp, scores), 'left')
        assert offset == pytest.approx(np.full(len(kp), sag), abs=1e-9)
        assert np.sign(offset[0]) == sign


def test_mirrored_clip_gives_the_same_offset():
    kp, scores = body(facing='left', sag=.07)
    mirrored = kp.copy()
    mirrored[..., 0] = 1000 - mirrored[..., 0]
    swap = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    mirrored, m_scores = mirrored[:, swap], scores[:, swap]
    assert near_side(m_scores) == 'right'
    a = signed_hip_offset(kp, ok_mask(kp, scores), 'left')
    b = signed_hip_offset(mirrored, ok_mask(mirrored, m_scores), 'right')
    assert np.allclose(a, b)


def test_vertical_body_or_hidden_joints_give_no_offset():
    kp, scores = body()
    kp[:, 15] = kp[:, 5] + [10., 300.]                       # ankle straight below the shoulder
    assert np.isnan(signed_hip_offset(kp, ok_mask(kp, scores), 'left')).all()
    kp, scores = body()
    scores[:, 11] = 0.
    assert np.isnan(signed_hip_offset(kp, ok_mask(kp, scores), 'left')).all()


def test_near_side_and_view_ratio():
    kp, scores = body(far_score=.4)
    assert near_side(scores) == 'left'
    assert shoulder_ratio(kp, scores) < POLICY.max_shoulder_ratio          # side-on
    front = kp.copy()
    front[:, 5], front[:, 6] = [200., 200.], [300., 200.]                  # shoulders 100 px apart
    front[:, 11], front[:, 12] = [220., 330.], [280., 330.]                # torso about 130 px
    assert shoulder_ratio(front, scores) > POLICY.max_shoulder_ratio
    scores[:, 6] = 0.
    assert shoulder_ratio(kp, scores) is None


def rep(elbows, sag=0., T=None):
    frames = [body(T=1, sag=sag, elbow_deg=e) for e in elbows]
    kp = np.concatenate([f[0] for f in frames])
    scores = np.concatenate([f[1] for f in frames])
    return kp, scores


def test_rep_features_read_depth_lockout_and_hips():
    elbows = np.r_[np.linspace(165, 80, 10), np.linspace(80, 165, 10)]
    kp, scores = rep(elbows, sag=.06)
    f = rep_features(kp, scores, np.arange(len(elbows)), 'left')
    assert f['depth'] == pytest.approx(np.percentile(elbows, 5), abs=.5)
    assert f['lockout'] == pytest.approx(np.percentile(elbows, 95), abs=.5)
    assert f['hip_sag'] == pytest.approx(.06, abs=1e-6) and f['hip_pike'] == pytest.approx(-.06, abs=1e-6)
    scores[:, 9] = 0.                                          # wrist hidden: no elbow checks
    hidden = rep_features(kp, scores, np.arange(len(elbows)), 'left')
    assert hidden['depth'] is None and hidden['lockout'] is None and hidden['hip_sag'] is not None


def norms_from(values_by_subject):
    rows = []
    for subject, values in values_by_subject.items():
        for depth, lockout, sag in values:
            rows.append(dict(subject=subject, depth=depth, lockout=lockout, hip_sag=sag, hip_pike=-sag))
    return build_norms(rows, dict(clips=['test']))


GOOD = {'a': [(75, 168, .01), (78, 170, .02), (72, 167, .0)],
        'b': [(80, 165, .015), (77, 169, .005), (74, 171, .02)],
        'c': [(70, 166, .01), (79, 168, .0), (76, 170, .012)]}


def test_correct_rep_passes_and_each_error_is_named():
    norms = norms_from(GOOD)
    assert norms['checks']['depth']['status'] == 'measured' and norms['checks']['depth']['subjects'] == 3
    assert norms['checks']['depth']['floor_applied']            # tiny spread: pose-noise floor wins
    good = check_rep(dict(depth=76, lockout=168, hip_sag=.01, hip_pike=-.01), norms)
    assert good['status'] == 'within_correct_range' and not good['issues']
    shallow = check_rep(dict(depth=115, lockout=168, hip_sag=.01, hip_pike=-.01), norms)
    assert shallow['issues'] == ['depth'] and 'Not deep enough' in shallow['checks'][0]['message']
    bent = check_rep(dict(depth=76, lockout=140, hip_sag=.01, hip_pike=-.01), norms)
    assert bent['issues'] == ['lockout']
    sag = check_rep(dict(depth=76, lockout=168, hip_sag=.12, hip_pike=-.12), norms)
    assert sag['issues'] == ['hip_sag'] and 'Hips sagging: 12%' in sag['checks'][2]['message']
    deeper = check_rep(dict(depth=40, lockout=179, hip_sag=.01, hip_pike=-.01), norms)
    assert deeper['issues'] == []                                 # deeper / straighter is not an error
    pike = check_rep(dict(depth=76, lockout=168, hip_sag=-.05, hip_pike=.05), norms)
    assert pike['issues'] == ['hip_pike']


def test_missing_values_and_missing_norms_are_reported_not_scored():
    norms = norms_from(GOOD)
    partial = check_rep(dict(depth=None, lockout=None, hip_sag=.01, hip_pike=-.01), norms)
    assert partial['status'] == 'partly_within_correct_range'
    assert [c['status'] for c in partial['checks'][:2]] == ['not_measured', 'not_measured']
    nothing = check_rep(dict(depth=None, lockout=None, hip_sag=None, hip_pike=None), norms)
    assert nothing['status'] == 'not_assessed'
    one_person = norms_from({'a': GOOD['a'] * 3})
    assert one_person['checks']['depth']['status'] == 'insufficient_data'
    assert check_rep(dict(depth=76, lockout=168, hip_sag=.01, hip_pike=-.01), one_person)['checks'][0]['status'] == 'no_reference_data'
    json.dumps(norms, allow_nan=False)
    assert set(CHECKS) == {'depth', 'lockout', 'hip_sag', 'hip_pike'}


# ---- Report integration -------------------------------------------------

def write_review(folder, frames):
    """frames: list of (elbow_deg, sag) per sample at 15 fps, side view."""
    parts = [body(T=1, sag=s, elbow_deg=e) for e, s in frames]
    kp = np.concatenate([p[0] for p in parts]).astype(np.float32)
    scores = np.concatenate([p[1] for p in parts]).astype(np.float32)
    np.savez(folder/'pose.npz', keypoints=kp, scores=scores, frame_ids=np.arange(len(frames)),
             track_ids=np.zeros(len(frames), int))
    return kp, scores


def rep_frames(depth, sag, n=20):
    down = np.linspace(165, depth, n // 2)
    return [(e, sag) for e in np.r_[down, down[::-1]]]


def norms_file(tmp_path):
    norms = norms_from(GOOD)
    norms['evaluation'] = dict(sensitivity=1.0, specificity=.8)
    path = tmp_path/'norms.json'
    path.write_text(json.dumps(norms))
    return path


def test_report_form_check_names_the_failing_rep_and_colours_it(tmp_path):
    from offline_analysis.form_norms import assess_report, write_form_overlay
    frames = rep_frames(76, .01) + rep_frames(120, .01) + rep_frames(76, .12)
    write_review(tmp_path, frames)
    reps = [dict(number=i + 1, start_sec=i * 20 / 15, end_sec=(i * 20 + 19) / 15) for i in range(3)]
    report = assess_report(dict(exercise='pushup', reps=reps), tmp_path, norms_path=norms_file(tmp_path))
    check = report['form_check']
    assert check['status'] == 'assessed' and check['side'] == 'left'
    assert check['reps_assessed'] == 3 and check['reps_within'] == 1
    assert check['issue_counts'] == {'depth': 1, 'hip_sag': 1}
    assert check['message'].startswith('1 of 3 reps within the correct-form range')
    assert check['evaluation']['specificity'] == .8
    assert [r['form_check']['issues'] for r in report['reps']] == [[], ['depth'], ['hip_sag']]
    assert report['reps'][1]['form_check']['issue_labels'] == ['not deep enough']
    assert 'form_check' not in reps[0]                                     # input not mutated
    assert write_form_overlay(report, tmp_path, tmp_path/'bands.npz')
    with np.load(tmp_path/'bands.npz') as saved:
        codes, joints = saved['codes'], saved['channel_joints'].tolist()
        assert list(saved['channels']) == ['depth', 'lockout', 'hip_sag', 'hip_pike']
        assert str(saved['side']) == 'left' and not bool(saved['diagnostic'])
        assert list(saved['legend_words']) == ['CORRECT RANGE', '', 'OUTSIDE CORRECT RANGE']
    assert joints[0] == [[7, 5, 9]] and joints[2] == [[11, 5, 13]]          # left elbow, left hip
    assert (codes[:20] == 0).all()                                          # rep 1: all green
    assert (codes[20:40, 0] == 2).all() and (codes[20:40, 1:] == 0).all()   # rep 2: depth red, lockout green
    assert (codes[40:, 2] == 2).all() and (codes[40:, [0, 1, 3]] == 0).all()  # rep 3: hip sag red
    with pytest.raises(FileExistsError):
        write_form_overlay(report, tmp_path, tmp_path/'bands.npz')
    json.dumps(report, allow_nan=False)


def test_front_view_pullups_and_missing_norms_are_not_judged(tmp_path):
    from offline_analysis.form_norms import assess_report, write_form_overlay
    kp, scores = write_review(tmp_path, rep_frames(76, .01))
    front = kp.copy()
    front[:, 5], front[:, 6] = [200., 200.], [300., 200.]
    front[:, 11], front[:, 12] = [220., 330.], [280., 330.]
    np.savez(tmp_path/'pose.npz', keypoints=front, scores=scores, frame_ids=np.arange(len(kp)),
             track_ids=np.zeros(len(kp), int))
    reps = [dict(number=1, start_sec=0., end_sec=19 / 15)]
    report = assess_report(dict(exercise='pushup', reps=reps), tmp_path, norms_path=norms_file(tmp_path))
    assert report['form_check']['status'] == 'view_not_supported' and 'side-on' in report['form_check']['message']
    assert 'form_check' not in report['reps'][0]
    assert not write_form_overlay(report, tmp_path, tmp_path/'none.npz') and not (tmp_path/'none.npz').exists()
    pull = assess_report(dict(exercise='pullup', reps=reps), tmp_path)
    assert pull['form_check']['status'] == 'no_reference_data'
    write_review(tmp_path, rep_frames(76, .01))             # side-on again: only the norms are missing
    missing = assess_report(dict(exercise='pushup', reps=reps), tmp_path, norms_path=tmp_path/'absent.json')
    assert missing['form_check']['status'] == 'no_reference_data'


def test_a_failing_check_is_not_painted_over_by_a_passing_one_on_the_same_joint():
    from scripts.render_pullup_phase_replay import BAND_COLORS, draw_joint_bands
    kp = np.zeros((17, 2))
    kp[[5, 7, 9]] = [[100, 100], [160, 100], [220, 100]]
    good = np.zeros(17, bool); good[[5, 7, 9]] = True
    elbow = [[7, 5, 9]]
    for codes in ([2, 0], [0, 2]):                          # depth fails / lockout fails, either order
        canvas = np.zeros((300, 300, 3), np.uint8)
        draw_joint_bands(canvas, kp, good, np.array(codes, np.int8), 'left', joints=[elbow, elbow])
        assert tuple(canvas[100, 160]) == BAND_COLORS[2]
