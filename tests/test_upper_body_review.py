import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.phase_review import phase_labels, source
from scripts.train_dl_v4 import VideoData, load_exercise_videos, split_videos
from scripts.upper_body_review import ANN, causal_sample_indices, match_events, peak_is_visible


class EventMatchingTests(unittest.TestCase):
    def test_matching_maximizes_cardinality_before_timing(self):
        result = match_events([1., 1.4], [.8, 1.1], .31)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (2, 0, 0))
        self.assertAlmostEqual(result['matched_completion_mae_sec'], .25)

    def test_extra_prediction_cannot_reuse_reference(self):
        result = match_events([1.], [.9, 1.05], .2)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 0))
        self.assertEqual(result['unmatched_prediction_indices'], [0])
        self.assertAlmostEqual(result['matches'][0]['timing_error_sec'], .05)

    def test_empty_and_missed_events_do_not_get_perfect_scores(self):
        self.assertIsNone(match_events([], [], .35)['f1'])
        self.assertEqual(match_events([1.], [], .35)['fn'], 1)
        self.assertEqual(match_events([], [1.], .35)['fp'], 1)
        self.assertEqual(match_events([1.], [2.], .35)['f1'], 0)

    def test_invalid_events_rejected(self):
        for refs, preds, tol in [([1, 1], [], .35), ([], [2, 1], .35),
                                 ([float('nan')], [], .35), ([], [], -1), ([], [], float('inf'))]:
            with self.subTest(refs=refs, preds=preds, tol=tol), self.assertRaises(ValueError):
                match_events(refs, preds, tol)

    def test_tolerance_is_inclusive(self):
        self.assertEqual(match_events([1.], [1.35], .35)['tp'], 1)


class CadenceAndGuardTests(unittest.TestCase):
    def test_causal_sampling_does_not_look_into_future(self):
        seconds = np.arange(61) / 60
        indices = causal_sample_indices(seconds, 15)
        np.testing.assert_array_equal(indices, np.arange(0, 61, 4))
        shifted = np.array([4., 4.07, 4.13, 4.23, 4.29])
        indices = causal_sample_indices(shifted, 10)
        np.testing.assert_array_equal(indices, [0, 1, 2])
        self.assertTrue(np.all(shifted[indices] <= np.array([4., 4.1, 4.2])))

    def test_invalid_sampling_inputs_rejected(self):
        for times, hz in [([], 15), ([0, 0], 15), ([1, 0], 15), ([0, 1], 0), ([0, np.nan], 15)]:
            with self.subTest(times=times, hz=hz), self.assertRaises(ValueError):
                causal_sample_indices(times, hz)

    def arm(self):
        kp = np.zeros((17, 2), dtype=float)
        scores = np.zeros(17, dtype=float)
        kp[[5, 7, 9]] = [[1, 2], [1, 1], [2, 1]]
        scores[[5, 7, 9]] = .8
        return kp, scores

    def test_peak_needs_visible_bent_arm(self):
        kp, scores = self.arm()
        self.assertTrue(peak_is_visible(kp, scores, .3, 95))
        kp[9] = [1, .1]
        self.assertFalse(peak_is_visible(kp, scores, .3, 95))

    def test_low_confidence_or_missing_arm_cannot_confirm_peak(self):
        kp, scores = self.arm()
        scores[7] = .2
        self.assertFalse(peak_is_visible(kp, scores, .3, 95))
        scores[7] = .8
        kp[7] = [0, 0]
        self.assertFalse(peak_is_visible(kp, scores, .3, 95))

    def test_guard_uses_more_confident_arm_not_most_bent_arm(self):
        kp, scores = self.arm()
        kp[[6, 8, 10]] = [[3, 3], [3, 2], [3, 1]]
        scores[[6, 8, 10]] = .9
        self.assertFalse(peak_is_visible(kp, scores, .3, 95))


class BoundaryAndSourceTests(unittest.TestCase):
    def test_upper_body_phases_preserve_partial_edges(self):
        for exercise in ('pullup', 'pushup'):
            record = dict(exercise=exercise, rows=[10, 20],
                          runs=[[10, 3], [11, 0], [12, 1], [14, 2], [16, 3], [18, 0], [20, 1]],
                          complete_reps=[[12, 18]])
            _, states, starts, ends = phase_labels(record)
            self.assertEqual(states[0], 3)
            self.assertEqual(states[-1], 1)
            self.assertEqual((starts.tolist(), ends.tolist()), ([2], [8]))
            with self.assertRaises(ValueError):
                phase_labels({**record, 'complete_reps': [[12, 19]]})

    def test_cycle_without_observed_start_rest_is_not_complete(self):
        with self.assertRaises(ValueError):
            phase_labels(dict(exercise='pushup', rows=[0, 8],
                              runs=[[0, 1], [2, 2], [4, 3], [6, 0]], complete_reps=[[0, 6]]))

    def test_all_reviewed_boundaries_are_consistent(self):
        manifest = json.loads((ANN / 'upper_body_boundaries_v1.json').read_text())
        for record in manifest['excerpts']:
            with self.subTest(video=record['video']):
                _, _, starts, ends = phase_labels(record)
                self.assertEqual(len(starts), len(record['complete_reps']))
                self.assertEqual(len(starts), len(ends))

    def test_mov_resolution_and_ambiguous_sources(self):
        with TemporaryDirectory() as d, patch('scripts.phase_review.ROOT', Path(d)):
            folder = Path(d) / 'data/raw/pullup'
            folder.mkdir(parents=True)
            (folder / 'clip.MOV').touch()
            (folder / 'clip.json').touch()
            video, pose = source('pullup', 'clip')
            self.assertEqual(video.suffix, '.MOV')
            self.assertEqual(pose.name, 'clip.npz')
            (folder / 'clip.mp4').touch()
            with self.assertRaises(ValueError):
                source('pullup', 'clip')


class SourceGroupTests(unittest.TestCase):
    def videos(self, groups):
        return [VideoData(str(i), np.zeros((4, 17, 2)), np.zeros(4), np.ones(4), source_group=g)
                for i, g in enumerate(groups)]

    def test_related_clips_never_cross_partitions(self):
        videos = self.videos(['a', 'a', 'b', 'c', 'b', 'd', 'd', 'e'])
        partitions = split_videos(videos)
        groups = [{v.source_group for v in part} for part in partitions]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(sum(map(len, partitions)), len(videos))
        self.assertTrue(all(partitions))

    def test_legacy_video_split_stays_identical(self):
        videos = self.videos([None] * 10)
        idx = np.arange(10)
        np.random.default_rng(42).shuffle(idx)
        train, val, test = split_videos(videos)
        self.assertEqual({v.vid_key for v in test}, {str(i) for i in idx[:2]})
        self.assertEqual({v.vid_key for v in val}, {str(i) for i in idx[2:4]})
        self.assertEqual({v.vid_key for v in train}, {str(i) for i in idx[4:]})

    def test_loader_preserves_group_metadata(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / 'pushup').mkdir()
            for stem in ('a', 'b'):
                np.savez(root / 'pushup' / (stem + '.npz'), keypoints=np.ones((4, 17, 2)),
                         frame_states=[0, 1, 2, 3], state_names=['pu_up', 'pu_descending', 'pu_bottom', 'pu_ascending'],
                         source_group='same_source')
            videos, _ = load_exercise_videos('pushup', root, root, verbose=False)
            self.assertEqual([v.source_group for v in videos], ['same_source', 'same_source'])


if __name__ == '__main__':
    unittest.main()
