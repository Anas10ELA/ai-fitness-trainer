import unittest

import numpy as np

from offline_analysis.pullup_session import PullupSessionDetector, SessionConfig, arm_posture
from offline_analysis.segmentation import segment_repetitions


def points():
    kp = np.ones((17, 2))*50
    kp[[5, 6]] = [[90, 100], [110, 100]]
    kp[[11, 12]] = [[90, 200], [110, 200]]
    kp[[7, 8]] = [[90, 150], [110, 150]]
    kp[[9, 10]] = [[90, 40], [110, 40]]
    return kp, np.ones(17)


def activate(detector):
    results = []
    for i in range(8):
        results.append(detector.update(i/10, 0 if i < 5 else 1, 'overhead'))
    return results


class EvidenceTests(unittest.TestCase):
    def test_overhead_and_released(self):
        kp, scores = points()
        self.assertEqual(arm_posture(kp, scores), 'overhead')
        kp[[9, 10], 1] = 230
        self.assertEqual(arm_posture(kp, scores), 'released')

    def test_translation_scale_and_mirror_invariant(self):
        kp, scores = points()
        for changed in (kp*3+30, kp*np.array([-1, 1])+[300, 0]):
            self.assertEqual(arm_posture(changed, scores), 'overhead')

    def test_missing_wrist_or_hip_abstains(self):
        for joint in (9, 11):
            kp, scores = points(); scores[joint] = .1
            self.assertEqual(arm_posture(kp, scores), 'unknown')

    def test_visible_ambiguous_geometry_is_not_missing_data(self):
        kp, scores = points(); kp[9, 1] = 230
        self.assertEqual(arm_posture(kp, scores), 'neutral')
        kp[[9, 10], 1] = 100
        self.assertEqual(arm_posture(kp, scores), 'neutral')

    def test_flexed_arms_are_not_release_evidence(self):
        kp, scores = points()
        kp[[9, 10], 1] = 120
        self.assertEqual(arm_posture(kp, scores), 'neutral')

    def test_sideways_image_abstains(self):
        kp, scores = points()
        self.assertEqual(arm_posture(kp[:, ::-1], scores), 'unknown')

    def test_raw_scores_above_one_are_supported(self):
        kp, scores = points()
        self.assertEqual(arm_posture(kp, scores*1.1), 'overhead')

    def test_nonfinite_and_zero_torso_abstain(self):
        kp, scores = points(); kp[9, 0] = np.nan
        self.assertEqual(arm_posture(kp, scores), 'unknown')
        kp, scores = points(); kp[[11, 12]] = kp[[5, 6]]
        self.assertEqual(arm_posture(kp, scores), 'unknown')


class LifecycleTests(unittest.TestCase):
    def test_brief_unconfirmed_movement_cannot_complete_a_count(self):
        d = PullupSessionDetector()
        phases = [0]*5+[1, 2, 3, 0]
        times = np.arange(len(phases))/10
        results = [d.update(t, p, 'overhead') for t,p in zip(times,phases)]
        gated = np.array([p if r.allow_counting else -1 for p,r in zip(phases,results)])
        reps, _ = segment_repetitions(times, gated, np.array([r.epoch for r in results]))
        self.assertEqual(len(reps), 0)
        self.assertFalse(any(e['kind']=='set_started' for r in results for e in r.events))

    def test_visible_neutral_top_preserves_whole_cycle(self):
        d = PullupSessionDetector()
        phases = [0]*5+[1]*3+[2]*3+[3]*3+[0]*3
        times = np.arange(len(phases))/10
        results = [d.update(t, p, 'neutral' if p==2 else 'overhead') for t,p in zip(times,phases)]
        gated = np.array([p if r.allow_counting else -1 for p,r in zip(phases,results)])
        reps, _ = segment_repetitions(times, gated, np.array([r.epoch for r in results]))
        self.assertEqual(len(reps), 1)
        self.assertFalse(any(e['kind']=='set_ended' for r in results for e in r.events))

    def test_neutral_cannot_arm_new_set(self):
        d = PullupSessionDetector()
        for i in range(20):
            r = d.update(i/10, 0, 'neutral')
            self.assertEqual(r.state, 'idle')
            self.assertFalse(r.allow_counting)

    def test_ready_then_start_emits_once(self):
        d = PullupSessionDetector(); results = activate(d)
        self.assertEqual(results[-1].state, 'active')
        self.assertEqual([e['kind'] for r in results for e in r.events], ['set_ready', 'set_started'])
        self.assertTrue(results[5].allow_counting)

    def test_motion_without_hanging_does_not_start(self):
        d = PullupSessionDetector()
        for i in range(20):
            r = d.update(i/10, (i%3)+1, 'overhead')
            self.assertFalse(r.allow_counting)
            self.assertFalse(r.events)

    def test_long_hang_pauses_without_ending_or_resetting_count_context(self):
        d = PullupSessionDetector(); activate(d)
        epoch = d.epoch
        for i in range(8, 60):
            r = d.update(i/10, 0, 'overhead')
            self.assertFalse(any(e['kind']=='set_ended' for e in r.events))
        self.assertEqual(r.state, 'paused')
        self.assertTrue(r.allow_counting)
        self.assertFalse(r.allow_feedback)
        self.assertEqual(d.epoch, epoch)
        r = d.update(6., 1, 'overhead')
        self.assertEqual(r.state, 'active')
        self.assertEqual(r.events[0]['kind'], 'set_resumed')

    def test_release_blocks_immediately_and_ends_once(self):
        d = PullupSessionDetector(); activate(d)
        events = []
        for i in range(8, 30):
            r = d.update(i/10, 2, 'released')
            self.assertFalse(r.allow_counting)
            self.assertFalse(r.allow_feedback)
            events.extend(r.events)
        self.assertEqual(r.state, 'ended')
        self.assertEqual([e['kind'] for e in events], ['set_ended'])
        self.assertAlmostEqual(events[0]['seconds'], 1.4)
        self.assertAlmostEqual(events[0]['evidence_since'], .8)

    def test_missing_pose_never_ends(self):
        d = PullupSessionDetector(); activate(d)
        for i in range(8, 50):
            r = d.update(i/10, -1, 'unknown')
            self.assertFalse(r.events)
        self.assertEqual(r.state, 'paused')
        self.assertFalse(r.allow_counting)

    def test_unknown_interrupts_release_timer(self):
        d = PullupSessionDetector(); activate(d)
        for i in range(8, 13):
            d.update(i/10, 0, 'released')
        d.update(1.3, -1, 'unknown')
        for i in range(14, 19):
            r = d.update(i/10, 0, 'released')
            self.assertFalse(r.events)
        self.assertNotEqual(r.state, 'ended')

    def test_brief_release_does_not_end_and_needs_hanging_reentry(self):
        d = PullupSessionDetector(); activate(d)
        d.update(.8, 0, 'released')
        r = d.update(.9, 2, 'overhead')
        self.assertFalse(r.allow_counting)
        for i in range(10, 15):
            r = d.update(i/10, 0, 'overhead')
        self.assertTrue(r.allow_counting)
        self.assertEqual(r.events[0]['kind'], 'set_resumed')

    def test_gap_does_not_accumulate_release_evidence(self):
        d = PullupSessionDetector(); activate(d)
        d.update(.8, 0, 'released')
        r = d.update(5., 0, 'released')
        self.assertEqual(r.reason, 'time_gap')
        self.assertFalse(r.events)
        self.assertEqual(r.state, 'paused')

    def test_identity_change_interrupts_and_does_not_auto_end(self):
        d = PullupSessionDetector(); activate(d)
        r = d.update(.8, 0, 'overhead', track_id=2)
        self.assertEqual(r.state, 'idle')
        self.assertEqual(r.events[0]['kind'], 'set_interrupted')
        self.assertFalse(r.allow_counting)
        self.assertFalse(d.update(.9, 2, 'overhead', track_id=2).events)

    def test_second_set_has_new_id(self):
        d = PullupSessionDetector(); activate(d)
        for i in range(8, 16):
            d.update(i/10, 0, 'released')
        for i in range(16, 21):
            r = d.update(i/10, 0, 'overhead')
        self.assertEqual(r.state, 'ready')
        self.assertEqual(r.set_id, 2)
        for i in range(21, 24):
            r = d.update(i/10, 1, 'overhead')
        self.assertEqual(r.events[0]['kind'], 'set_started')

    def test_invalid_inputs(self):
        for kwargs in (dict(seconds=np.nan), dict(phase=4), dict(posture='yes'), dict(track_id=-1)):
            values = dict(seconds=0., phase=0, posture='overhead'); values.update(kwargs)
            with self.assertRaises(ValueError):
                PullupSessionDetector().update(**values)
        d = PullupSessionDetector(); d.update(1., 0, 'overhead')
        with self.assertRaises(ValueError):
            d.update(1., 0, 'overhead')
        with self.assertRaises(ValueError):
            SessionConfig(release_sec=0.)

    def test_repetition_cannot_bridge_occlusion(self):
        d = PullupSessionDetector()
        phases = [0]*5+[1]*3+[2]*2+[-1]+[3]*3+[0]*6
        times = np.arange(len(phases))/10
        results = [d.update(t, p, 'unknown' if p == -1 else 'overhead') for t,p in zip(times, phases)]
        gated = np.array([p if r.allow_counting else -1 for p,r in zip(phases,results)])
        reps, _ = segment_repetitions(times, gated, np.array([r.epoch for r in results]))
        self.assertEqual(reps, [])


if __name__ == '__main__':
    unittest.main()
