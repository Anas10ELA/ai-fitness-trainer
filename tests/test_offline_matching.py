from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from offline_analysis.features import FeatureSeries, joint_angle, upper_body_features
from offline_analysis.matching import (AlignmentPolicy, ComparisonContext, align_phase,
                                      compare_repetition, local_cost, validate_context)
from offline_analysis.segmentation import canonical_phases, segment_repetitions
from scripts.compare_offline_reps import compare_files, load_reviewed
from scripts.prepare_offline_pose import prepare


def series(t, values, confidence=None, segments=None):
    t = np.asarray(t, dtype=float)
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = np.column_stack([x, x / 2])
    names = ('elbow_deg', 'shoulder_deg', 'hip_deg', 'pelvis_x', 'pelvis_y')[:x.shape[1]]
    units = ('degrees', 'degrees', 'degrees', 'torso_lengths', 'torso_lengths')[:x.shape[1]]
    return FeatureSeries(t, np.zeros(len(t), int) if segments is None else np.asarray(segments), x,
                         np.ones_like(x) if confidence is None else confidence, names, units)


def context(source='source', **kwargs):
    return ComparisonContext('pushup', 'standard_floor_candidate', 'side', 'right', 'left', source, **kwargs)


class SegmentTests(unittest.TestCase):
    def test_complete_cycle_and_partial_edges(self):
        states = np.array([3, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2])
        reps, rejected = segment_repetitions(np.arange(11) / 10, states, np.zeros(11, int))
        self.assertEqual([r.boundaries() for r in reps], [(2, 4, 6, 8)])
        self.assertEqual([r['reason'] for r in rejected], ['partial_start_without_rest', 'partial_end_or_discontinuity'])

    def test_missing_phase_never_creates_complete_rep(self):
        for p in ([0, 1, 3, 0], [0, 1, 2, -1, 3, 0], [0, 1, 2, 0]):
            reps, _ = segment_repetitions(np.arange(len(p)) / 10, np.array(p), np.zeros(len(p), int))
            self.assertEqual(reps, [])

    def test_track_change_and_clock_gap_break_cycles(self):
        p = np.array([0, 1, 2, 3, 0])
        for t, s in [(np.arange(5) / 10, [0, 0, 0, 1, 1]), ([0, .1, .2, .8, .9], [0]*5)]:
            self.assertEqual(segment_repetitions(t, p, np.array(s))[0], [])

    def test_phase_semantics_reverse_between_pushup_and_pullup(self):
        t = np.arange(10) / 10
        reps, _ = segment_repetitions(t, np.array([0, 1, 1, 1, 2, 3, 3, 3, 3, 0]), np.zeros(10, int))
        self.assertAlmostEqual(reps[0].durations(t, 'pushup')['eccentric_sec'], .3)
        self.assertAlmostEqual(reps[0].durations(t, 'pullup')['eccentric_sec'], .4)
        self.assertAlmostEqual(reps[0].durations(t, 'pushup')['turn_interval_sec'], .1)

    def test_merged_model_vocabulary_rejected(self):
        with self.assertRaises(ValueError):
            canonical_phases(np.array([0, 1]), ['pu_down', 'pu_top', 'pu_pulling'], 'pullup')

    def test_unmerged_names_can_have_different_storage_order(self):
        names = ['pu_top', 'pu_hanging', 'pu_lowering', 'pu_pulling']
        np.testing.assert_array_equal(canonical_phases(np.array([1, 3, 0, 2]), names, 'pullup'), [0, 1, 2, 3])


class FeatureTests(unittest.TestCase):
    def test_angle_preserves_translation_scale_and_rotation(self):
        p = np.array([[[1., 2.], [1., 1.], [2., 1.]]])
        a, q = joint_angle(p, np.ones((1, 3)), (0, 1, 2))
        self.assertAlmostEqual(a[0], 90.)
        rotation = np.array([[0., -1.], [1., 0.]])
        b, _ = joint_angle((p @ rotation) * 3 + 50, np.ones((1, 3)), (0, 1, 2))
        np.testing.assert_allclose(a, b)

    def test_degenerate_and_missing_angle_abstain(self):
        p = np.ones((2, 3, 2)); p[1, 1] = np.nan
        a, q = joint_angle(p, np.ones((2, 3)), (0, 1, 2))
        self.assertTrue(np.isnan(a).all())
        self.assertFalse(q.any())

    def test_filter_edges_are_not_trusted_for_angle_matching(self):
        p = np.ones((3, 17, 2)); p[:, 8] = [2, 2]; p[:, 10] = [2, 3]
        edge = np.zeros((3, 17), bool); edge[1, 8] = True
        f = upper_body_features(np.arange(3) / 30, np.zeros(3, int), p, p, np.ones((3, 17)), side='right', filter_edge=edge)
        self.assertTrue(np.isnan(f.values[1, 0]))
        self.assertEqual(f.confidence[1, 0], 0.)


class AlignmentTests(unittest.TestCase):
    def test_identical_phase_zero_cost(self):
        s = series(np.arange(15) / 30, np.linspace(160, 80, 15))
        a = align_phase(s, s)
        self.assertEqual(a['status'], 'matched')
        self.assertEqual(a['accumulated_cost'], 0.)
        self.assertEqual(a['reference_index_per_user'], list(range(15)))

    def test_slowed_phase_aligns_without_changing_seconds(self):
        values = np.linspace(160, 80, 15)
        ref = series(np.arange(15) / 30, values)
        user = series(np.arange(30) / 30, np.repeat(values, 2))
        a = align_phase(user, ref)
        self.assertEqual(a['status'], 'matched')
        self.assertEqual(a['accumulated_cost'], 0.)
        self.assertAlmostEqual(user.seconds[-1], 29/30)

    def test_visibility_missing_required_joint_abstains(self):
        s = series(np.arange(10) / 30, np.arange(10))
        confidence = s.confidence.copy(); confidence[5, 0] = 0
        a = align_phase(replace(s, confidence=confidence), s)
        self.assertEqual(a['status'], 'insufficient_visibility_or_band')

    def test_diagonal_band_rejects_off_diagonal_cheating(self):
        s = series(np.arange(4) / 30, [0, 0, 50, 100])
        r = series(np.arange(4) / 30, [0, 50, 100, 100])
        a = align_phase(s, r, AlignmentPolicy(relative_band=0.))
        self.assertEqual(a['path'], [[0,0],[1,1],[2,2],[3,3]])
        self.assertGreater(a['accumulated_cost'], 0)

    def test_extreme_warp_is_rejected_not_relabelled_good(self):
        user = series(np.arange(30) / 30, np.zeros(30))
        ref = series(np.arange(3) / 30, np.zeros(3))
        a = align_phase(user, ref, AlignmentPolicy(relative_band=1., max_repeated_steps=2))
        self.assertEqual(a['status'], 'excessive_temporal_warp')

    def test_discontinuity_and_size_limits(self):
        s = series(np.arange(10) / 30, np.arange(10))
        self.assertEqual(align_phase(s, s, AlignmentPolicy(max_cells=4))['status'], 'alignment_size_limit')
        broken = replace(s, segments=np.r_[np.zeros(5, int), np.ones(5, int)])
        self.assertEqual(align_phase(broken, s)['status'], 'discontinuous_phase')

    def test_local_cost_weights_and_scale_have_explicit_units(self):
        a = series([0, .05], np.array([[100, 50], [100, 50]]))
        b = series([0, .05], np.array([[110, 65], [110, 65]]))
        np.testing.assert_allclose(local_cost(a, b, AlignmentPolicy()), 1.)


class ComparisonTests(unittest.TestCase):
    def cycle(self, speed=1):
        t = np.arange(0, 2 * speed + .0001, 1/30)
        phase_time = t / speed
        elbow = np.interp(phase_time, [0, .7, 1., 2.], [160, 80, 80, 160])
        return series(t, np.column_stack([elbow, elbow/2, np.full(len(t), 170.), phase_time, phase_time/2]))

    def test_context_mismatch_and_reference_approval_gate(self):
        for other in [replace(context(), variant='knee_supported'), replace(context(), facing='right'),
                      replace(context(), view='unknown'), replace(context(), side='left')]:
            with self.subTest(other=other), self.assertRaises(ValueError):
                validate_context(context(), other, True)
        with self.assertRaises(ValueError):
            validate_context(context(), context('reference'), False)
        validate_context(context(), context('reference', approved=True, reviewer='reviewer-id', version='v1'), False)

    def test_raw_tempo_survives_alignment_and_no_score_invented(self):
        user, ref = self.cycle(2), self.cycle()
        result = compare_repetition(user, ref, [0,1.4,2.,4.], [0,.7,1.,2.], context(), context('ref'), diagnostic=True)
        self.assertEqual(result['status'], 'compared')
        self.assertEqual(result['duration_ratio'], 2.)
        self.assertIsNone(result['overall_score'])
        self.assertEqual(result['user_duration_sec'], 4.)
        self.assertEqual([p['phase'] for p in result['phases']], ['departure', 'turn', 'return'])

    def test_optional_metric_does_not_steer_path_and_low_coverage_is_null(self):
        ref = self.cycle()
        values = ref.values.copy(); values[:, 2] += 25
        confidence = ref.confidence.copy(); confidence[5:17, 4] = 0
        user = replace(ref, values=values, confidence=confidence)
        result = compare_repetition(user, ref, [0,.7,1.,2.], [0,.7,1.,2.], context(), context('ref'), diagnostic=True)
        phase = result['phases'][0]
        self.assertAlmostEqual(phase['metrics']['hip_deg']['signed_mean'], 25.)
        self.assertEqual(phase['accumulated_cost'], 0.)
        self.assertIsNone(phase['metrics']['pelvis_y']['mae'])
        self.assertLess(phase['metrics']['pelvis_y']['coverage_fraction'], .8)

    def test_pose_shift_does_not_become_pelvis_motion_difference(self):
        ref = self.cycle()
        values = ref.values.copy(); values[:, 3:] += 100
        result = compare_repetition(replace(ref, values=values), ref, [0,.7,1.,2.], [0,.7,1.,2.],
                                    context(), context('ref'), diagnostic=True)
        for p in result['phases']:
            self.assertLess(p['metrics']['pelvis_x']['mae'], 1e-12)

    def test_rep_cannot_cross_segment_or_malformed_bounds(self):
        ref = self.cycle()
        user = replace(ref, segments=(ref.seconds > 1).astype(int))
        with self.assertRaises(ValueError):
            compare_repetition(user, ref, [0,.7,1.,2.], [0,.7,1.,2.], context(), context('ref'), diagnostic=True)
        with self.assertRaises(ValueError):
            compare_repetition(ref, ref, [0,1.,.7,2.], [0,.7,1.,2.], context(), context('ref'), diagnostic=True)

    def test_single_frame_phase_abstains(self):
        a = series([0.], [90.])
        self.assertEqual(align_phase(a, a)['status'], 'insufficient_phase_samples')

    def test_units_mismatch_is_rejected(self):
        s = self.cycle()
        with self.assertRaises(ValueError):
            align_phase(s, replace(s, units=('radians',) + s.units[1:]))


class FileIntegrationTests(unittest.TestCase):
    def files(self, root):
        n = 31
        p = np.full((n, 17, 2), [150., 100.])
        p[:, [5, 6]] = [[120, 100], [180, 100]]
        p[:, [11, 12]] = [[130, 200], [170, 200]]
        p[:, [7, 8]] = [[100, 130], [200, 130]]
        p[:, [9, 10]] = [[110, 160], [190, 160]]
        p[:, [13, 14]] = [[120, 250], [180, 250]]
        scores = np.ones((n, 17))
        ids = np.arange(n)
        source, normalized, labels = root/'source.npz', root/'normalized.npz', root/'labels.npz'
        np.savez(source, keypoints=p, scores=scores, frame_ids=ids)
        prepare(source, normalized, cfr_fps=30.)
        states = np.zeros(n, int); states[3:10] = 1; states[10:15] = 2; states[15:25] = 3
        fields = dict(exercise='pushup', source_video='source', exercise_variant='standard_floor_candidate',
            frame_ids=ids, keypoints=p, scores=scores, frame_states=states,
            state_names=['pu_plank', 'pu_descending', 'pu_bottom', 'pu_ascending'],
            rep_starts=[3], rep_ends=[25], label_origin='synthetic_test', coach_approved=False)
        np.savez(labels, **fields)
        ctx = root/'context.json'
        data = dict(exercise='pushup', variant='standard_floor_candidate', view='side',
                    side='right', facing='left', source_id='source')
        ctx.write_text(json.dumps(dict(user=data, reference=data)))
        return source, normalized, labels, ctx, fields

    def test_roundtrip_no_overwrite_and_no_false_ground_truth(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            _, normal, labels, ctx, _ = self.files(root)
            out = root/'report.json'
            report = compare_files(normal, normal, labels, labels, ctx, out, diagnostic=True)
            self.assertFalse(report['automatic_rep_detection'])
            self.assertFalse(report['independent_evaluation'])
            self.assertEqual(report['user_boundaries']['complete_reps'], 1)
            self.assertEqual(report['repetitions'][0]['status'], 'compared')
            self.assertEqual(json.loads(out.read_text())['repetitions'][0]['overall_score'], None)
            with self.assertRaises(FileExistsError):
                compare_files(normal, normal, labels, labels, ctx, out, diagnostic=True)
            with self.assertRaises(ValueError):
                compare_files(normal, normal, labels, labels, ctx, root/'strict.json')

    def test_wrong_pose_or_variant_cannot_reuse_labels(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            _, normal, labels, _, fields = self.files(root)
            for altered in [dict(exercise_variant='knee_supported_pushup'),
                            dict(keypoints=fields['keypoints'] + 1), dict(rep_ends=[24])]:
                with self.subTest(altered=list(altered)):
                    np.savez(labels, **{**fields, **altered})
                    with self.assertRaises(ValueError):
                        load_reviewed(normal, labels, context())

    def test_changed_source_hash_rejected(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            source, normal, labels, _, _ = self.files(root)
            np.savez(source, changed=True)
            with self.assertRaises(ValueError):
                load_reviewed(normal, labels, context())


if __name__ == '__main__':
    unittest.main()
