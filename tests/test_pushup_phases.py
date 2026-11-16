"""Model-free push-up phases from the elbow-angle curve."""
import numpy as np
import pytest

from offline_analysis.pushup_phases import POLICY, pushup_phases
from offline_analysis.segmentation import segment_repetitions


FPS = 15


def plant(kp, wrist, at=(260., 220.)):
    """Translate each frame so the given wrist stays on the floor at `at`: in a push-up the
    hands are planted and the body moves (the hands-planted gate rejects the reverse)."""
    kp += np.asarray(at) - kp[:, wrist][:, None, :]
    return kp


def pose_from_elbow(theta_deg, *, side='left', planted=True):
    """COCO-17 clip whose `side` elbow has exactly the given interior angle."""
    T = len(theta_deg)
    kp = np.zeros((T, 17, 2))
    kp[:] = np.linspace(50, 400, 17)[:, None] + [0, 300]       # arbitrary non-zero joints
    shoulder, elbow, wrist = (5, 7, 9) if side == 'left' else (6, 8, 10)
    theta = np.radians(theta_deg)
    kp[:, shoulder] = [200, 100]
    kp[:, elbow] = [200, 160]
    kp[:, wrist] = kp[:, elbow] + 60*np.column_stack([np.sin(theta), -np.cos(theta)])
    for joints, x in (((11, 12), 300.), ((13, 14), 380.), ((15, 16), 460.)):   # a plank: hips and legs in line
        kp[:, joints] = [x, 100.]
    if planted:
        plant(kp, wrist)
    return kp, np.full((T, 17), .9)


def curve(cycles, *, top=165., bottom=80., rest=.6, down=.6, hold=.3, up=.6, lead=None, tail=None):
    """Elbow angle for `cycles` push-ups; lead/tail override the first/last rest."""
    def ramp(a, b, seconds):
        n = max(2, round(seconds*FPS))
        return a + (b - a)*(.5 - .5*np.cos(np.linspace(0, np.pi, n)))
    parts = [np.full(round((rest if lead is None else lead)*FPS), top)]
    for k in range(cycles):
        parts += [ramp(top, bottom, down), np.full(round(hold*FPS), bottom), ramp(bottom, top, up)]
        parts.append(np.full(round((rest if k < cycles-1 or tail is None else tail)*FPS), top))
    return np.concatenate(parts)


def run(theta, **kwargs):
    kp, scores = pose_from_elbow(theta, side=kwargs.pop('pose_side', 'left'))
    drop = kwargs.pop('hide', None)
    if drop is not None:
        scores[drop, 7] = 0.
    t = np.arange(len(theta)) / FPS
    segments = np.zeros(len(theta), dtype=np.int64)
    result = pushup_phases(kp, scores, t, segments, **kwargs)
    reps, rejected = segment_repetitions(t, result['states'], segments)
    return result, reps, rejected, t


def test_counts_clean_cycles_and_orders_phases():
    result, reps, rejected, t = run(curve(4))
    assert len(reps) == 4 and not rejected
    states = result['states']
    assert set(states.tolist()) == {0, 1, 2, 3} and states[0] == 0 and states[-1] == 0
    for rep in reps:
        durations = rep.durations(t, 'pushup')
        # Descent and ascent exclude the slow ends near the top and the bottom
        # (those belong to plank and bottom by definition), so each is shorter
        # than the 0.6 s ramp; the whole cycle still spans the movement.
        assert .2 <= durations['eccentric_sec'] <= .6 and .2 <= durations['concentric_sec'] <= .6
        assert durations['eccentric_sec'] == pytest.approx(durations['concentric_sec'], abs=.1)
        assert durations['turn_interval_sec'] >= .3
        assert durations['total_sec'] == pytest.approx(1.5, abs=.35)
        assert np.min(result['elbow_deg'][rep.turn:rep.return_start]) < 90


def test_shallow_and_deep_repetitions_segment_the_same_way():
    deep = run(curve(3, bottom=60.))[1]
    shallow = run(curve(3, bottom=120.))[1]
    assert len(deep) == len(shallow) == 3


def test_small_elbow_movement_is_not_a_repetition():
    theta = 165 - 10*(1 - np.cos(np.linspace(0, 8*np.pi, 150)))      # 20 degree wobble
    result, reps, _, _ = run(theta)
    assert not reps and (result['states'] == 0).all()
    assert POLICY.min_amplitude_deg == 25.


def test_clip_cut_mid_repetition_is_not_counted_at_either_edge():
    full = curve(3)
    bottom = int(np.argmin(full[:40]))                               # inside the first cycle
    result, reps, rejected, _ = run(full[bottom:])                   # starts at the bottom
    assert len(reps) == 2 and rejected[0]['reason'] == 'partial_start_without_rest'
    assert result['states'][0] in (2, 3)
    last_bottom = len(full) - 1 - int(np.argmin(full[::-1][:40]))
    result, reps, rejected, _ = run(full[:last_bottom + 3])          # ends just after the bottom
    assert len(reps) == 2 and rejected[-1]['reason'] == 'partial_end_or_discontinuity'
    result, reps, _, _ = run(curve(2)[:-14])                         # ends on the way back up
    assert len(reps) == 1


def test_a_dropped_pose_frame_is_bridged_but_a_real_gap_is_not():
    theta = curve(3)
    middle = int(np.argmin(theta[:40])) - 3
    # side is forced: the helper only animates the left arm, and hiding two of
    # its frames would otherwise make the (static) right arm the more visible one.
    result, reps, _, _ = run(theta, hide=[middle, middle + 1], side='left')   # 2 frames
    assert len(reps) == 3 and result['bridged'][[middle, middle + 1]].all()
    assert np.isnan(result['elbow_deg'][middle]) and result['states'][middle] >= 0
    gap = list(range(middle, middle + 6))                            # 6 frames = 0.4 s
    result, reps, rejected, _ = run(theta, hide=gap, side='left')
    assert len(reps) == 2 and (result['states'][gap] == -1).all()
    assert not result['bridged'].any()


def test_arm_is_chosen_once_and_can_be_forced():
    result, reps, _, _ = run(curve(2), pose_side='right')
    assert result['side'] == 'left'                                  # equal visibility: first arm
    forced, forced_reps, _, _ = run(curve(2), pose_side='right', side='right')
    assert forced['side'] == 'right' and len(forced_reps) == 2
    with pytest.raises(ValueError):
        run(curve(1), side='both')


def test_invisible_arm_gives_unknown_states_not_plank():
    kp, scores = pose_from_elbow(curve(2))
    scores[:, [7, 8]] = 0.
    t = np.arange(len(kp)) / FPS
    result = pushup_phases(kp, scores, t, np.zeros(len(kp), dtype=np.int64))
    assert (result['states'] == -1).all()


def test_segments_are_never_joined():
    theta = curve(2)
    kp, scores = pose_from_elbow(theta)
    t = np.arange(len(theta)) / FPS
    cut = int(np.argmin(theta[:40]))
    segments = (np.arange(len(theta)) >= cut).astype(np.int64)
    result = pushup_phases(kp, scores, t, segments)
    reps, _ = segment_repetitions(t, result['states'], segments)
    assert len(reps) == 1                                            # the cut cycle is lost


# ---- Upload artifacts and body-line measurement ------------------------

def side_pushup_pose(theta_deg, *, sag_deg=0.):
    """Side-view skeleton: straight body (minus sag at the hip), left arm elbow = theta."""
    kp, scores = pose_from_elbow(theta_deg, planted=False)
    T = len(theta_deg)
    depth = (165 - np.asarray(theta_deg)) / 85          # 0 at the top, 1 at the bottom
    bend = np.radians(sag_deg) * depth
    for joint in (5, 6):
        kp[:, joint] = [200, 100]
    hip = np.column_stack([np.full(T, 300.), 100 + 100*np.tan(bend)])
    for joint in (11, 12):
        kp[:, joint] = hip
    for joint, x in ((13, 380.), (14, 380.), (15, 460.), (16, 460.)):
        kp[:, joint] = np.column_stack([np.full(T, x), np.full(T, 100.)])
    return plant(kp, 9), scores


def write_job(folder, theta, **pose):
    kp, scores = side_pushup_pose(theta, **pose)
    np.savez(folder/'pose.npz', keypoints=kp.astype(np.float32), scores=scores.astype(np.float32),
             frame_ids=np.arange(len(theta)), track_ids=np.zeros(len(theta), int))


def test_upload_artifacts_feed_the_shared_report_pipeline(tmp_path):
    from offline_analysis.rep_assessment import add_repetition_assessments
    from scripts.predict_pushup_phases import analyse
    from scripts.review_uploaded_video import build_report
    write_job(tmp_path, curve(3), sag_deg=12.)
    prediction, sessions = analyse(tmp_path/'pose.npz', tmp_path/'prediction.npz', tmp_path/'sessions.npz', cfr_fps=FPS)
    assert prediction['predicted_complete_cycles'] == 3 and prediction['arm'] == 'left'
    assert [e['kind'] for e in sessions['events']] == ['set_started', 'set_ended']
    with pytest.raises(ValueError):                       # never overwrite
        analyse(tmp_path/'pose.npz', tmp_path/'prediction.npz', tmp_path/'sessions.npz', cfr_fps=FPS)
    report = build_report(tmp_path, prediction, sessions, 'pushup')
    assert report['completed_cycles'] == 3 and report['measurement_version'] == 'descriptive_rep_v3'
    for rep in report['reps']:
        elbow, movement = rep['assessment']['elbow'], rep['assessment']['movement']
        assert elbow['status'] == 'measured' and elbow['p05_deg'] < 95 and elbow['p95_deg'] > 150
        assert movement['status'] == 'measured' and movement['kind'] == 'pushup_body_line'
        assert movement['body_line_max_deg'] == pytest.approx(180, abs=3)       # straight at the top
        assert movement['body_line_min_deg'] < 172                              # hips drop at the bottom
        assert movement['knee_median_deg'] > 160            # legs extended (the fixture's sagging hip bends it a little)
        assert rep['set_id'] == 1 and 'pull_height' not in movement
    assert any('Body line' in w for w in report['warnings'])
    assert not any('wrist line' in w for w in report['warnings'])
    assert add_repetition_assessments(report, tmp_path) is report


def test_long_pause_starts_a_new_set(tmp_path):
    from scripts.predict_pushup_phases import analyse
    write_job(tmp_path, np.concatenate([curve(2), np.full(7*FPS, 165.), curve(2)]))
    _, sessions = analyse(tmp_path/'pose.npz', tmp_path/'prediction.npz', tmp_path/'sessions.npz', cfr_fps=FPS)
    assert [(e['kind'], e['set_id']) for e in sessions['events']] == [
        ('set_started', 1), ('set_ended', 1), ('set_started', 2), ('set_ended', 2)]
    with np.load(tmp_path/'sessions.npz') as saved:
        assert set(saved['set_ids'].tolist()) == {1, 2} and 'active' in saved['session_states']


# ---- Posture gate: an elbow bend while getting up is not a push-up ------

def test_cycle_that_ends_on_the_knees_is_rejected(tmp_path):
    from offline_analysis.pushup_phases import posture_gate
    from scripts.predict_pushup_phases import analyse
    theta = curve(3)
    kp, scores = side_pushup_pose(theta)
    t = np.arange(len(theta)) / FPS
    segments = np.zeros(len(theta), dtype=np.int64)
    result = pushup_phases(kp, scores, t, segments)
    reps, _ = segment_repetitions(t, result['states'], segments)
    kept, rejected, checks = posture_gate(kp, scores, reps, 'left')
    assert len(kept) == 3 and not rejected and {c['status'] for c in checks} == {'same_posture'}

    # During the third cycle the athlete drops to the knees: ankles swing up.
    start = reps[2].turn
    kneeling = kp.copy()
    kneeling[start:, [15, 16]] = [380., 20.]
    kept, rejected, _ = posture_gate(kneeling, scores, reps, 'left')
    assert len(kept) == 2 and rejected[0]['reason'] == 'posture_changed_not_a_pushup'
    assert rejected[0]['change_deg']['knee'] > 25

    np.savez(tmp_path/'pose.npz', keypoints=kneeling.astype(np.float32), scores=scores.astype(np.float32),
             frame_ids=np.arange(len(theta)), track_ids=np.zeros(len(theta), int))
    prediction, _ = analyse(tmp_path/'pose.npz', tmp_path/'prediction.npz', tmp_path/'sessions.npz', cfr_fps=FPS)
    assert prediction['predicted_complete_cycles'] == 2
    assert prediction['rejected_cycles'][-1]['reason'] == 'posture_changed_not_a_pushup'
    with np.load(tmp_path/'prediction.npz') as saved:
        dropped = slice(reps[2].start, reps[2].end)
        assert (saved['smoothed_states'][dropped] == -1).all()        # shown as unknown, not as phases
        assert (saved['raw_states'][dropped] >= 0).any()              # the raw labels are kept for audit


def test_knee_supported_pushups_pass_and_hidden_legs_are_unverified():
    from offline_analysis.pushup_phases import posture_gate
    theta = curve(2)
    kp, scores = side_pushup_pose(theta)
    kp[:, [15, 16]] = [380., 20.]                                     # knees bent throughout
    t = np.arange(len(theta)) / FPS
    segments = np.zeros(len(theta), dtype=np.int64)
    reps, _ = segment_repetitions(t, pushup_phases(kp, scores, t, segments)['states'], segments)
    kept, rejected, checks = posture_gate(kp, scores, reps, 'left')
    assert len(kept) == 2 and not rejected and checks[0]['status'] == 'same_posture'
    scores[:, [13, 14, 15, 16]] = 0.                                  # legs out of frame
    kept, rejected, checks = posture_gate(kp, scores, reps, 'left')
    assert len(kept) == 2 and not rejected
    assert checks[0] == dict(status='unverified', reason='legs_not_visible')


def test_impossible_leg_reading_does_not_reject_a_pushup():
    """Clip 003: the ankle jumps onto the shoulder line (body line ~3 deg) mid-plank."""
    from offline_analysis.pushup_phases import posture_gate
    theta = curve(2)
    kp, scores = side_pushup_pose(theta)
    t = np.arange(len(theta)) / FPS
    segments = np.zeros(len(theta), dtype=np.int64)
    reps, _ = segment_repetitions(t, pushup_phases(kp, scores, t, segments)['states'], segments)
    glitch = kp.copy()
    end = reps[0].end
    glitch[end:end + 3, 15] = kp[end:end + 3, 5] + (kp[end:end + 3, 5] - kp[end:end + 3, 11]) * .3   # ankle beyond the shoulder
    kept, rejected, checks = posture_gate(glitch, scores, reps, 'left')
    assert len(kept) == 2 and not rejected



# ---- Hands planted: arm movement while standing is not a push-up --------

def _reps(kp, scores, theta):
    t = np.arange(len(theta)) / FPS
    segments = np.zeros(len(theta), dtype=np.int64)
    reps, _ = segment_repetitions(t, pushup_phases(kp, scores, t, segments)['states'], segments)
    return reps


def test_planted_hands_pass_and_arm_curls_or_pullups_are_rejected():
    from offline_analysis.pushup_phases import hands_planted_gate
    theta = curve(3)
    pushup, scores = side_pushup_pose(theta)                       # wrists fixed, body moves
    reps = _reps(pushup, scores, theta)
    kept, rejected = hands_planted_gate(pushup, scores, reps, 'left')
    assert len(reps) == 3 and len(kept) == 3 and not rejected

    curl, scores = pose_from_elbow(theta, planted=False)             # shoulder fixed, wrist moves
    reps = _reps(curl, scores, theta)
    kept, rejected = hands_planted_gate(curl, scores, reps, 'left')
    assert len(reps) == 3 and not kept and rejected[0]['reason'] == 'hands_not_planted'

    pullup = pushup.copy()
    pullup[..., 1] *= -1                                             # mirrored: wrists ABOVE the shoulders
    reps = _reps(pullup, scores, theta)
    kept, rejected = hands_planted_gate(pullup, scores, reps, 'left')
    assert reps and not kept and rejected[0]['wrists_below_share'] == 0


def test_hidden_wrists_are_kept_unverified():
    from offline_analysis.pushup_phases import hands_planted_gate
    theta = curve(2)
    kp, scores = side_pushup_pose(theta)
    reps = _reps(kp, scores, theta)
    scores[:, [9, 10]] = 0.
    kept, rejected = hands_planted_gate(kp, scores, reps, 'left')
    assert len(kept) == len(reps) and not rejected


def test_a_squat_with_moving_arms_is_not_a_pushup():
    """Reported in live use: a squat was counted as a push-up."""
    from offline_analysis.pushup_phases import hands_planted_gate
    theta = curve(3)
    kp, scores = side_pushup_pose(theta)
    reps = _reps(kp, scores, theta)
    depth = (165 - np.asarray(theta)) / 85                          # 0 standing, 1 at the bottom
    squat = kp.copy()
    squat[:, 13] = squat[:, 11] + np.column_stack([60 * np.sin(np.radians(90 * depth)), 80 * np.cos(np.radians(90 * depth))])
    squat[:, 15] = squat[:, 13] + [0., 80.]                           # knee angle falls by ~90 deg each rep
    kept, rejected = hands_planted_gate(squat, scores, reps, 'left')
    assert not kept and rejected[0]['reason'] == 'knees_bending_like_a_squat'

    hanging = kp.copy()
    hanging[:, [11, 12, 13, 14, 15, 16], 1] = hanging[:, [9, 10], 1].mean(axis=1, keepdims=True) + 40.   # hips and legs BELOW the wrists
    kept, rejected = hands_planted_gate(hanging, scores, reps, 'left')
    assert not kept and rejected[0]['wrists_below_hips_share'] == 0


def test_kneeling_with_hips_folded_is_not_a_pushup_but_a_knee_pushup_is():
    """Reported in live use: on all fours, hips up, bending the arms counted as reps."""
    from offline_analysis.pushup_phases import hands_planted_gate
    theta = curve(3)
    kp, scores = side_pushup_pose(theta)
    reps = _reps(kp, scores, theta)
    knee_pushup = kp.copy()                                           # knees on the floor, thigh in line
    knee_pushup[:, [15, 16]] = knee_pushup[:, [13, 14]] + [0., 80.]   # shins down to the floor
    kept, rejected = hands_planted_gate(knee_pushup, scores, reps, 'left')
    assert len(kept) == 3 and not rejected
    folded = knee_pushup.copy()
    folded[:, [13, 14]] = folded[:, [11, 12]] + [10., 90.]            # knee straight below the hip: thigh vertical
    folded[:, [15, 16]] = folded[:, [13, 14]] + [80., 0.]
    kept, rejected = hands_planted_gate(folded, scores, reps, 'left')
    assert not kept and rejected[0]['reason'] == 'kneeling_with_hips_folded' and rejected[0]['thigh_pitch_deg'] > 60
    front = folded.copy()                                             # facing the camera: the rule does not apply
    front[:, 5], front[:, 6] = front[:, 5] - [0., 0.], front[:, 5] + [150., 0.]
    front[:, 11], front[:, 12] = front[:, 11], front[:, 11] + [120., 0.]
    kept, rejected = hands_planted_gate(front, scores, reps, 'left')
    assert not any(r['reason'] == 'kneeling_with_hips_folded' for r in rejected)
