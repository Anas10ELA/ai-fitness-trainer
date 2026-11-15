import copy
import json

import numpy as np
import pytest

from offline_analysis.rep_assessment import add_repetition_assessments


def fixture(folder):
    t = np.arange(61)/15
    xy = np.ones((61, 17, 2))*100
    theta = np.radians(100+50*np.sin(t*3))
    for s, e, w, offset in ((5, 7, 9, 0), (6, 8, 10, 50)):
        xy[:, s] = [100+offset, 100]
        xy[:, e] = [110+offset, 100]
        xy[:, w, 0] = 110+offset-10*np.cos(theta)
        xy[:, w, 1] = 100+10*np.sin(theta)
    pose = dict(keypoints=xy, scores=np.ones((61, 17)), frame_ids=np.arange(61), track_ids=np.zeros(61))
    prediction = dict(grid_seconds=t, source_rows=np.arange(61), grid_segments=np.zeros(61), source_frame_ids=np.arange(61))
    np.savez(folder/'sessions.npz', grid_seconds=t)
    reps = []
    for i, (a, b, c, d) in enumerate(((0, .4, .8, 1.2), (1.2, 1.6, 2, 2.4), (2.4, 2.8, 3.2, 4)), 1):
        reps.append(dict(number=i, set_id=1, start_sec=a, end_sec=d, duration_sec=d-a,
                         ascent_sec=b-a, top_interval_sec=c-b, descent_sec=d-c,
                         quality_status='not_assessed', quality_score=None))
    report = dict(reps=reps, quality_score=None, audio_ready=False)
    return report, pose, prediction


def assess(folder, report, pose, prediction):
    np.savez(folder/'pose.npz', **pose)
    np.savez(folder/'prediction.npz', **prediction)
    return add_repetition_assessments(report, folder)


def test_measured_angles_and_tempo_are_descriptive_and_leave_source_unchanged(tmp_path):
    report, pose, prediction = fixture(tmp_path)
    original = copy.deepcopy(report)
    result = assess(tmp_path, report, pose, prediction)
    assert report == original
    a = result['reps'][2]['assessment']
    assert a['elbow']['status'] == 'measured'
    assert a['elbow']['coverage_fraction'] == pytest.approx(1)
    assert 0 < a['elbow']['span_deg'] < 100
    assert a['tempo']['median_sec'] == pytest.approx(1.2)
    assert a['tempo']['delta_percent'] == pytest.approx(100/3)
    assert result['quality_score'] is None
    assert all(r['quality_score'] is None for r in result['reps'])
    assert 'voice_script' not in result and not result['audio_ready']
    json.dumps(result, allow_nan=False)


def test_translation_scale_and_mirror_invariance(tmp_path):
    report, pose, prediction = fixture(tmp_path)
    baseline = assess(tmp_path, report, pose, prediction)
    pose['keypoints'] *= [-3, 3]
    pose['keypoints'] += [800, 500]
    changed = assess(tmp_path, report, pose, prediction)
    for left, right in zip(baseline['reps'], changed['reps']):
        assert left['assessment']['elbow']['span_deg'] == pytest.approx(right['assessment']['elbow']['span_deg'])


@pytest.mark.parametrize('failure', ['occlusion', 'nan', 'zero', 'degenerate'])
def test_missing_phase_or_invalid_joint_abstains(tmp_path, failure):
    report, pose, prediction = fixture(tmp_path)
    if failure == 'occlusion':
        pose['scores'][7:12, [7, 8]] = 0
    elif failure == 'nan':
        pose['keypoints'][7:12, [7, 8]] = np.nan
    elif failure == 'zero':
        pose['keypoints'][7:12, [7, 8]] = 0
    else:
        pose['keypoints'][7:12, 9] = pose['keypoints'][7:12, 7]
        pose['keypoints'][7:12, 10] = pose['keypoints'][7:12, 8]
    elbow = assess(tmp_path, report, pose, prediction)['reps'][0]['assessment']['elbow']
    assert elbow['status'] == 'unavailable'
    assert elbow['span_deg'] is None
    assert elbow['reason'] == 'insufficient_phase_visibility'


def test_side_is_fixed_for_whole_set_not_switched_for_each_rep(tmp_path):
    report, pose, prediction = fixture(tmp_path)
    pose['scores'][:19, [6, 8, 10]] = 0
    pose['scores'][37:, [6, 8, 10]] = 0
    pose['scores'][20:35, [5, 7, 9]] = 0
    reps = assess(tmp_path, report, pose, prediction)['reps']
    assert {r['assessment']['elbow']['side'] for r in reps} == {'left'}
    assert reps[1]['assessment']['elbow']['status'] == 'unavailable'


@pytest.mark.parametrize('failure', ['track', 'segment', 'duplicate', 'misalignment', 'gap'])
def test_discontinuities_never_produce_angle_measurement(tmp_path, failure):
    report, pose, prediction = fixture(tmp_path)
    if failure == 'track':
        pose['track_ids'][8:] = 2
    elif failure == 'segment':
        prediction['grid_segments'][8:] = 1
    elif failure == 'duplicate':
        prediction['source_rows'][8] = 7
        prediction['source_frame_ids'][8] = 7
    elif failure == 'misalignment':
        prediction['source_frame_ids'][8] = 500
    else:
        prediction['grid_seconds'][8] = prediction['grid_seconds'][7]+.001
        np.savez(tmp_path/'sessions.npz', grid_seconds=prediction['grid_seconds'])
    elbow = assess(tmp_path, report, pose, prediction)['reps'][0]['assessment']['elbow']
    assert elbow['status'] == 'unavailable'
    assert elbow['span_deg'] is None


def test_tempo_never_compares_different_sets_or_too_few_cycles(tmp_path):
    report, pose, prediction = fixture(tmp_path)
    report['reps'][2]['set_id'] = 2
    result = assess(tmp_path, report, pose, prediction)
    assert all(r['assessment']['tempo']['delta_percent'] is None for r in result['reps'])


def test_missing_pose_keeps_timing_and_abstains_from_geometry(tmp_path):
    report, _, _ = fixture(tmp_path)
    result = add_repetition_assessments(report, tmp_path)
    assert result['reps'][0]['assessment']['elbow']['reason'] == 'missing_or_misaligned_pose'
    assert result['reps'][0]['assessment']['tempo']['status'] == 'compared'
    assert add_repetition_assessments(result, tmp_path) is result


def test_empty_report_does_not_require_pose_files(tmp_path):
    result = add_repetition_assessments({'reps': []}, tmp_path)
    assert result['reps'] == []


# ---- Whole-body cycle measurements -------------------------------------

def pullup_fixture(folder, *, sway_px=0., right_top_extra=0.):
    """Back-view skeleton: torso 100 px, hands fixed, body rises 60 px per cycle."""
    t = np.arange(61)/15
    rise = 30*(1 - np.cos(2*np.pi*t/1.2))                  # 0 at the hang, 60 at the top
    sway = sway_px*np.sin(2*np.pi*t/1.2)
    xy = np.zeros((61, 17, 2))
    for joint, dx in ((9, -40), (10, 40)):
        xy[:, joint] = [300 + dx, 100]                     # hands stay on the bar
    for joint, dx in ((5, -20), (6, 20)):
        xy[:, joint] = np.column_stack([np.full(61, 300. + dx), 220 - rise])
    for joint, dx in ((11, -15), (12, 15)):
        xy[:, joint] = np.column_stack([300 + dx + sway, 320 - rise])
    for joint, dx in ((13, -15), (14, 15)):
        xy[:, joint] = np.column_stack([300 + dx + sway, 420 - rise])
    xy[:, 15:] = xy[:, 13:15] + [0, 90]
    xy[:, 0:5] = np.column_stack([np.full(61, 300.), 190 - rise])[:, None, :]
    for elbow, shoulder, wrist, extra in ((7, 5, 9, 0.), (8, 6, 10, right_top_extra)):
        middle = (xy[:, shoulder] + xy[:, wrist]) / 2
        out = np.sign(xy[0, shoulder, 0] - 300) * (10 + (60 + extra)*rise/60)
        xy[:, elbow] = middle + np.column_stack([out, np.zeros(61)])
    pose = dict(keypoints=xy, scores=np.ones((61, 17)), frame_ids=np.arange(61), track_ids=np.zeros(61))
    prediction = dict(grid_seconds=t, source_rows=np.arange(61), grid_segments=np.zeros(61), source_frame_ids=np.arange(61))
    np.savez(folder/'sessions.npz', grid_seconds=t)
    reps = [dict(number=i+1, set_id=1, start_sec=a, end_sec=a+1.2, duration_sec=1.2, ascent_sec=.4,
                 top_interval_sec=.4, descent_sec=.4, quality_status='not_assessed', quality_score=None)
            for i, a in enumerate((0., 1.2, 2.4))]
    return dict(reps=reps, quality_score=None, warnings=[]), pose, prediction


def test_pull_height_and_sway_in_torso_lengths(tmp_path):
    report, pose, prediction = pullup_fixture(tmp_path, sway_px=10.)
    result = assess(tmp_path, report, pose, prediction)
    m = result['reps'][0]['assessment']['movement']
    assert m['status'] == 'measured' and m['unit'] == 'torso_lengths' and m['visible_fraction'] == 1
    assert m['shoulder_to_hands_hang'] == pytest.approx(1.2, abs=.03)     # 120 px / 100 px torso
    assert m['shoulder_to_hands_top'] == pytest.approx(.6, abs=.03)
    assert m['pull_height'] == pytest.approx(.6, abs=.04)
    assert m['hip_sway'] == pytest.approx(.2, abs=.03)                    # +-10 px, P5-P95
    assert m['nose_to_hands_top'] == pytest.approx(.3, abs=.03)           # nose stays below the hands
    assert abs(m['top_elbow_difference_deg']) < 1e-6
    assert set(m['arms']) == {'left', 'right'} and m['arms']['left']['bottom_deg'] > m['arms']['left']['top_deg']
    assert result['quality_score'] is None and result['measurement_version'] == 'descriptive_rep_v3'
    assert sum('wrist line' in w for w in result['warnings']) == 1
    json.dumps(result, allow_nan=False)


def test_movement_is_scale_invariant_and_detects_arm_difference(tmp_path):
    report, pose, prediction = pullup_fixture(tmp_path, sway_px=10., right_top_extra=25.)
    base = assess(tmp_path, report, pose, prediction)['reps'][1]['assessment']['movement']
    assert base['top_elbow_difference_deg'] > 5          # the right elbow bends more at the top
    pose['keypoints'] = pose['keypoints']*2.5 + [40, 70]
    scaled = assess(tmp_path, report, pose, prediction)['reps'][1]['assessment']['movement']
    for key in ('pull_height', 'hip_sway', 'shoulder_to_hands_top', 'top_elbow_difference_deg'):
        assert scaled[key] == pytest.approx(base[key], abs=1e-6)


def test_movement_abstains_and_never_substitutes_a_hidden_wrist(tmp_path):
    report, pose, prediction = pullup_fixture(tmp_path)
    pose['scores'][:, 11] = 0                                   # one hip never visible
    hidden = assess(tmp_path, report, pose, prediction)['reps'][0]['assessment']['movement']
    assert hidden['status'] == 'unavailable' and hidden['reason'] == 'insufficient_visibility'
    assert hidden['pull_height'] is None

    report, pose, prediction = pullup_fixture(tmp_path)
    pose['scores'][:, [10, 0]] = 0                              # right wrist and nose hidden
    pose['keypoints'][:, 10] = [900, 900]                       # garbage must not leak in
    one = assess(tmp_path, report, pose, prediction)['reps'][0]['assessment']['movement']
    assert one['status'] == 'measured' and one['pull_height'] == pytest.approx(.6, abs=.04)
    assert one['nose_to_hands_top'] is None and set(one['arms']) == {'left'}
    assert one['top_elbow_difference_deg'] is None

    report, pose, prediction = pullup_fixture(tmp_path)
    pose['track_ids'][8:] = 2
    broken = assess(tmp_path, report, pose, prediction)['reps'][0]['assessment']['movement']
    assert broken['reason'] == 'discontinuous_tracking'


def test_stored_v1_report_is_re_enriched_without_duplicate_warnings(tmp_path):
    report, pose, prediction = pullup_fixture(tmp_path)
    first = assess(tmp_path, report, pose, prediction)
    old = dict(first, measurement_version='descriptive_rep_v1')
    again = add_repetition_assessments(old, tmp_path)
    assert again['measurement_version'] == 'descriptive_rep_v3'
    assert len(again['warnings']) == len(set(again['warnings'])) == len(first['warnings'])
