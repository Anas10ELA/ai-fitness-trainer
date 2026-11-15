import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.phase_pilot import (assert_disjoint, fit_exercise, score_states,
                                 source_weights, temporal_features)


class PhasePilotTests(unittest.TestCase):
    def test_history_is_past_only_and_prefix_invariant(self):
        times = np.arange(8) / 10
        base = np.arange(8)[:, None]
        full = temporal_features(base, times)
        np.testing.assert_array_equal(full[3], [1, 2, 3])
        np.testing.assert_array_equal(full[0], [0, 0, 0])
        np.testing.assert_array_equal(full[:4], temporal_features(base[:4], times[:4]))

    def test_time_lags_do_not_depend_on_frame_rate(self):
        for fps in (10, 30):
            times = np.arange(fps + 1) / fps
            x = temporal_features(times[:, None], times)
            np.testing.assert_allclose(x[-1], [.8, .9, 1])

    def test_bad_clocks_and_future_lags_rejected(self):
        for times, lags in [([0, 0], [0]), ([0, np.nan], [0]), ([0, 1], [-.1])]:
            with self.subTest(times=times, lags=lags), self.assertRaises(ValueError):
                temporal_features(np.ones((2, 1)), times, lags)

    def test_each_source_has_equal_total_training_weight(self):
        w = source_weights([2, 8])
        self.assertAlmostEqual(w[:2].sum(), w[2:].sum())
        self.assertAlmostEqual(w.mean(), 1)

    def test_alias_and_known_group_cannot_cross_splits(self):
        keys = ("source_group", "raw_sha256", "source_fingerprint", "split_group")
        a, b = ({k: "a" for k in keys}, {k: "b" for k in keys})
        assert_disjoint([a], [b])
        for key in keys:
            with self.subTest(key=key), self.assertRaises(ValueError):
                assert_disjoint([a], [{**b, key: a[key]}])

    def test_absent_state_is_not_perfect_recall(self):
        result = score_states([0, 0, 1], [0, 1, 1], 3)
        self.assertEqual(result["recall"], [.5, 1., None])
        self.assertEqual(result["balanced_accuracy_present_states"], .75)

    def test_model_export_and_source_metrics(self):
        def clip(name):
            return dict(state_names=["a", "b", "c"],
                        features=np.tile(np.eye(3), (4, 1)), states=np.tile(np.arange(3), 4),
                        frames=12, clip_id=name, variant="test", frame_ids=np.arange(12),
                        seconds=np.arange(12) / 10)
        with TemporaryDirectory() as d:
            result = fit_exercise("test", [clip("train")], [clip("validation")], Path(d))
            self.assertEqual(result["mean_clip_balanced_accuracy"], 1)
            self.assertAlmostEqual(result["mean_clip_baseline_balanced_accuracy"], 1 / 3)
            with np.load(Path(d) / "test.npz", allow_pickle=False) as model:
                self.assertFalse(bool(model["production_ready"]))
