import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.phase_review import phase_labels
from scripts.train_dl_v4 import build_sample_weights, load_exercise_videos


class ReviewTests(unittest.TestCase):
    def test_offsets_inclusive_and_return_phase(self):
        names, states, starts, ends = phase_labels(dict(
            exercise="mountain_climber", rows=[100,110], cycles=[[102,104,106,108]]))
        self.assertEqual(names[3], "mc_returning")
        self.assertEqual(states.tolist(), [0,0,1,1,2,2,3,3,3,0,0])
        self.assertEqual(starts.tolist(), [2])
        self.assertEqual(ends.tolist(), [8])

    def test_overlapping_or_outside_reps_do_not_export(self):
        for cycles in ([[0,2,5],[5,7,9]], [[0,3,12]], [[1,1,2]]):
            with self.subTest(cycles=cycles), self.assertRaises(ValueError):
                phase_labels(dict(exercise="high_knees", rows=[0,10], cycles=cycles))

    def test_unrated_rep_keeps_default_weight(self):
        w = build_sample_weights(5,np.array([0,2]),np.array([1,4]),np.array([-1,0]))
        np.testing.assert_allclose(w,[.5,.5,.1,.1,.1])

    def test_partial_squat_preserves_states_without_counting_a_rep(self):
        _, states, starts, ends = phase_labels(dict(
            exercise="squat", rows=[10,15], runs=[[10,1],[12,2],[13,3],[15,0]],
            complete_reps=[]))
        self.assertEqual(states.tolist(), [1,1,2,3,3,0])
        self.assertEqual(len(starts), 0)
        self.assertEqual(len(ends), 0)

    def test_complete_squat_must_return_to_standing(self):
        record = dict(exercise="squat", rows=[0,8],
                      runs=[[0,0],[1,1],[3,2],[5,3],[7,0]], complete_reps=[[1,7]])
        _, _, starts, ends = phase_labels(record)
        self.assertEqual(starts.tolist(), [1])
        self.assertEqual(ends.tolist(), [7])
        with self.assertRaises(ValueError):
            phase_labels({**record, "complete_reps": [[1,6]]})

    def test_squat_intervals_must_cover_excerpt_in_order(self):
        for runs in ([[1,1]], [[0,1],[0,2]], [[0,99]], [[0,1],[9,2]]):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                phase_labels(dict(exercise="squat", rows=[0,8], runs=runs, complete_reps=[]))

    def test_loader_does_not_truncate_or_relabel_bad_annotations(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            ex = root/"high_knees"
            ex.mkdir()
            fields = dict(keypoints=np.ones((4,17,2)),state_names=["standing","up","down"])
            for name,states in [("valid",[0,1,2,0]),("short",[0,1,2]),("unknown",[0,1,-1,0])]:
                np.savez(ex/(name+".npz"), **fields, frame_states=states)
            videos,_ = load_exercise_videos("high_knees",root,root,verbose=False)
            self.assertEqual([v.vid_key for v in videos],["high_knees/valid"])
