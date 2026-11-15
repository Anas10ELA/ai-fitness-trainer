import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from offline_analysis.normalization import normalize_spatial, pixels_from_unit_xy, resample_series
from scripts.prepare_offline_pose import load_pose_input, prepare


def pose(n=31):
    p = np.full((n, 17, 2), [150., 100.])
    p[:, [5, 6]] = [[120, 100], [180, 100]]
    p[:, [11, 12]] = [[130, 200], [170, 200]]
    p += np.arange(n)[:, None, None] * np.array([1., .25])
    return p, np.ones((n, 17)), np.arange(n) / 30, np.zeros(n, dtype=int)


class SpatialTests(unittest.TestCase):
    def test_translation_and_uniform_scale_invariant(self):
        p, c, t, s = pose()
        a = normalize_spatial(p, c, t, s)
        b = normalize_spatial(p * 2.5 + [17, -33], c, t, s)
        np.testing.assert_allclose(a.body_xy, b.body_xy, atol=1e-12)
        np.testing.assert_allclose(a.trajectory_xy, b.trajectory_xy, atol=1e-12)

    def test_fixed_origin_preserves_hip_translation(self):
        result = normalize_spatial(*pose())
        np.testing.assert_allclose(result.body_xy[:, [11, 12]].mean(1), 0., atol=1e-12)
        self.assertAlmostEqual(result.trajectory_xy[-1, [11, 12], 0].mean(), .3)
        np.testing.assert_allclose(result.body_xy * result.scale_px[:, None, None]
                                   + result.hip_center_px[:, None], pose()[0])

    def test_missing_hips_do_not_return_raw_pixels(self):
        p, c, t, s = pose()
        c[12, 11] = .1
        result = normalize_spatial(p, c, t, s)
        self.assertTrue(np.isnan(result.body_xy[12]).all())
        self.assertTrue((result.confidence[12] == 0).all())
        self.assertTrue(np.isfinite(result.body_xy[13]).all())

    def test_missing_joint_and_zero_sentinel_remain_missing(self):
        p, c, t, s = pose()
        p[5, 0] = 0
        p[8, 1] = np.nan
        result = normalize_spatial(p, c, t, s)
        self.assertTrue(np.isnan(result.body_xy[5, 0]).all())
        self.assertTrue(np.isnan(result.body_xy[8, 1]).all())

    def test_scale_is_segment_median_not_framewise(self):
        p, c, t, s = pose()
        p[5, [5, 6], 1] -= 200
        result = normalize_spatial(p, c, t, s)
        np.testing.assert_allclose(result.scale_px, 100.)
        self.assertLess(result.body_xy[5, 5, 1], -2.9)

    def test_unreliable_scale_abstains(self):
        p, c, t, s = pose()
        c[:, [5, 6]] = 0
        result = normalize_spatial(p, c, t, s)
        self.assertTrue(np.isnan(result.body_xy).all())
        self.assertTrue(np.isnan(result.scale_px).all())

    def test_pixel_conversion_uses_width_and_height(self):
        np.testing.assert_allclose(pixels_from_unit_xy([[.5, .5]], 1920, 1080), [[960, 540]])

    def test_noncontiguous_id_never_merges_segments(self):
        p, c, t, _ = pose(30)
        s = np.repeat([5, 9, 5], 10)
        result = normalize_spatial(p, c, t, s)
        np.testing.assert_array_equal(result.segments, np.repeat([0, 1, 2], 10))

    def test_malformed_clock_shapes_and_scores_rejected(self):
        p, c, t, s = pose()
        for pp, cc, tt, ss in [(p[:, :16], c, t, s), (p, c * np.nan, t, s),
                               (p, c, np.zeros_like(t), s), (p, c, t, s.astype(float))]:
            with self.subTest(), self.assertRaises(ValueError):
                normalize_spatial(pp, cc, tt, ss)


class TemporalTests(unittest.TestCase):
    def signal(self, t, y, confidence=None, segments=None, **kwargs):
        return resample_series(t, np.asarray(y)[:, None, None],
            np.ones((len(t), 1)) if confidence is None else np.asarray(confidence)[:, None],
            np.zeros(len(t), dtype=int) if segments is None else np.asarray(segments), **kwargs)

    def test_upsampling_preserves_duration_without_inventing_observations(self):
        t = np.arange(16) / 15
        r = self.signal(t, 2 * t, target_hz=30)
        self.assertEqual(len(r.seconds), 31)
        self.assertEqual(r.seconds[-1], 1.)
        np.testing.assert_allclose(r.values[:, 0, 0], 2 * r.seconds)
        self.assertEqual(r.observed.sum(), 16)
        self.assertTrue(np.all(r.confidence[1::2, 0] == .5))

    def test_irregular_timestamps_not_frame_numbers(self):
        t = np.array([0., .04, .11, .18])
        r = self.signal(t, 3 * t, target_hz=50)
        np.testing.assert_allclose(r.values[:, 0, 0], 3 * r.seconds, atol=1e-12)
        self.assertEqual(r.seconds[-1], .18)

    def test_long_gap_not_interpolated_or_compressed(self):
        t = np.array([0., .05, .1, .5, .55, .6])
        r = self.signal(t, t, target_hz=20)
        gap = (r.seconds > .10001) & (r.seconds < .49999)
        self.assertTrue(np.isnan(r.values[gap]).all())
        self.assertTrue((r.confidence[gap] == 0).all())
        self.assertAlmostEqual(r.seconds[-1], .6)

    def test_segment_boundary_does_not_interpolate_people(self):
        r = self.signal([0., .05, .1, .15], [0, 0, 100, 100],
                        segments=[1, 1, 2, 2], target_hz=40)
        self.assertTrue(np.all(np.isin(r.values[np.isfinite(r.values)], [0., 100.])))
        self.assertNotIn(.075, r.seconds)

    def test_short_missing_joint_is_discounted(self):
        t = np.arange(7) / 30
        y = t.copy(); y[3] = np.nan
        r = self.signal(t, y, confidence=[1, 1, .8, 0, .6, 1, 1])
        self.assertAlmostEqual(r.values[3, 0, 0], .1)
        self.assertAlmostEqual(r.confidence[3, 0], .3)
        self.assertFalse(r.observed[3, 0])
        self.assertEqual((r.left_source_row[3, 0], r.right_source_row[3, 0]), (2, 4))

    def test_antialias_suppresses_high_frequency_before_60_to_30(self):
        t = np.arange(241) / 60
        r = self.signal(t, np.sin(2 * np.pi * 25 * t), target_hz=30)
        interior = (r.seconds > .5) & (r.seconds < 3.5)
        self.assertLess(np.sqrt(np.mean(r.values[interior, 0, 0] ** 2)), .05)
        self.assertTrue(r.filtered.all())
        self.assertFalse(r.observed.any())
        self.assertTrue(r.filter_edge[0, 0])

    def test_no_extrapolation_of_missing_edge(self):
        r = self.signal([0., .05, .1, .15], [np.nan, 1, 1, np.nan], confidence=[0, 1, 1, 0], target_hz=20)
        self.assertTrue(np.isnan(r.values[[0, -1]]).all())

    def test_sample_limit_and_bad_rate_rejected(self):
        for kwargs in [dict(target_hz=0), dict(target_hz=500), dict(max_output_samples=5)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.signal([0., 1.], [0., 1.], **kwargs)


class ImportTests(unittest.TestCase):
    def create(self, root, **extra):
        p, c, _, _ = pose()
        path = root / 'source.npz'
        np.savez(path, keypoints=p, scores=c, frame_ids=np.arange(len(p)), **extra)
        return path

    def test_clock_never_guessed_from_nominal_fps(self):
        with TemporaryDirectory() as d:
            path = self.create(Path(d), nominal_fps=30.)
            with self.assertRaises(ValueError):
                load_pose_input(path)
            self.assertEqual(load_pose_input(path, cfr_fps=30.)[-1], 'estimated_from_explicit_cfr_assumption')

    def test_explicit_cut_splits_even_if_track_unchanged(self):
        with TemporaryDirectory() as d:
            path = self.create(Path(d), decoder_seconds=np.arange(31) / 30, decoder_clock_valid=True)
            result = load_pose_input(path, cut_rows=[15])
            self.assertEqual(result[3][14], 0)
            self.assertEqual(result[3][15], 1)
            self.assertIn('not_pts_verified', result[-1])

    def test_export_keeps_sources_and_metadata_without_form_claims(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            path = self.create(root)
            before = path.read_bytes()
            out = root / 'prepared.npz'
            report = prepare(path, out, cfr_fps=30.)
            self.assertEqual(before, path.read_bytes())
            self.assertEqual(report['stage'], 'normalization_only_not_reference_comparison')
            with np.load(out, allow_pickle=False) as data:
                self.assertFalse(data['reference_approved'])
                self.assertEqual(data['grid_body_xy'].shape, (31, 17, 2))
            with self.assertRaises(FileExistsError):
                prepare(path, out, cfr_fps=30.)


if __name__ == '__main__':
    unittest.main()
