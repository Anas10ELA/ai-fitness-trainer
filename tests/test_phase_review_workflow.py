import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.label_tool_v2 import LabelSession, Rep, pack_unrated, seed_review_data
from scripts.phase_review import phase_labels


class PhaseReviewWorkflowTests(unittest.TestCase):
    def seed(self):
        names, states, starts, ends = phase_labels(dict(
            exercise="burpee", rows=[0,9], cycles=[[1,3,5,7,9]]))
        return dict(keypoints=np.ones((10,17,2)), scores=np.ones((10,17)),
                    frame_states=states, state_names=names, rep_starts=starts, rep_ends=ends,
                    rep_qualities=np.array([-1]), exercise="burpee", video_id="seed",
                    source_video="raw", source_group="external/burpee/raw", source_fingerprint="abc",
                    source_pose_row_start=5, source_pose_row_end=14, frame_ids=np.arange(100,110),
                    label_origin="assistant_visual_review", nominal_fps=30.,
                    decoder_seconds=np.arange(10)/30, decoder_clock_valid=True,
                    exercise_variant="burpee_with_knee_supported_pushup")

    def test_seed_roundtrip_keeps_variant_clock_and_embedded_points(self):
        seed = self.seed()
        existing, provenance = seed_review_data(seed, "burpee", "seed")
        session = LabelSession(seed["keypoints"], seed["scores"], "burpee", "seed", existing)
        final = pack_unrated(session._pack_partial())
        with TemporaryDirectory() as d:
            path = Path(d)/"review.npz"
            np.savez_compressed(path, **provenance, **final)
            with np.load(path, allow_pickle=False) as saved:
                for k in ("keypoints", "scores", "frame_ids", "decoder_seconds", "exercise_variant"):
                    np.testing.assert_array_equal(saved[k], seed[k])
                self.assertEqual(str(saved["label_origin"]), "interactive_review")
                self.assertFalse(bool(saved["coach_approved"]))
                self.assertEqual(saved["rep_qualities"].tolist(), [-1])
                self.assertEqual(saved["state_names"].tolist(), seed["state_names"].tolist())

    def test_unknown_quality_is_not_shown_as_a_rating(self):
        rep = Rep(0)
        rep.quality = -1
        self.assertFalse(rep.is_rated)
        self.assertEqual(rep.quality_pct, 0)
        self.assertEqual(rep.quality_color(), (80,80,80))
        rep.quality = 0
        self.assertTrue(rep.is_rated)

    def test_phase_only_can_finish_a_partial_clip_without_reps(self):
        session = LabelSession(np.ones((3,17,2)), np.ones((3,17)), "squat", "partial",
                               allow_empty_reps=True)
        with patch("cv2.namedWindow"), patch("cv2.resizeWindow"), patch("cv2.imshow"), \
                patch("cv2.destroyWindow"), patch("cv2.waitKey", return_value=ord("d")):
            final = pack_unrated(session.run())
        self.assertEqual(final["rep_starts"].tolist(), [])
        self.assertEqual(final["frame_states"].shape, (3,))

    def test_corrupt_seed_states_and_rep_bounds_rejected(self):
        for field, value in (("frame_states", np.full(10,99)),
                             ("rep_ends", np.array([10])), ("rep_starts", np.array([-1]))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                seed_review_data({**self.seed(), field:value}, "burpee", "seed")
