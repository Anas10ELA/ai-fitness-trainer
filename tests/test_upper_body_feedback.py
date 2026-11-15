import unittest

import numpy as np

from angles import get_joint_angles
from exercises import Exercise, REGISTRY
from feedback import FeedbackEngine


def side_pose(hip_y=100):
    kp = np.zeros((17,2), dtype=np.float32)
    for s,h,a,e,w in ((5,11,15,7,9), (6,12,16,8,10)):
        kp[s], kp[h], kp[a] = (100,100), (200,hip_y), (300,100)
        kp[e], kp[w] = (100,140), (140,140)
    kp[[13,14]] = (250,(hip_y + 100)/2)
    return kp


class UpperBodyFeedbackTests(unittest.TestCase):
    def message(self, exercise, state, elbow=120, body=180, n=6):
        engine = FeedbackEngine(cooldown_scale=0)
        for _ in range(n):
            result = engine.evaluate(exercise, {"Left Elbow":elbow, "Body Align":body}, state, None)
        return result

    def test_real_pushup_checkpoint_state_activates_depth_cue(self):
        msg,_ = self.message(Exercise.PUSHUP,"pu_bottom")
        self.assertEqual(msg, REGISTRY[Exercise.PUSHUP].mistake_messages["not_deep"])

    def test_real_pullup_checkpoint_state_activates_peak_cue(self):
        msg,_ = self.message(Exercise.PULLUP,"pu_top")
        self.assertEqual(msg, REGISTRY[Exercise.PULLUP].mistake_messages["not_pulled"])

    def test_merged_and_transition_states_do_not_claim_terminal_position(self):
        for exercise,state in ((Exercise.PULLUP,"pu_down"), (Exercise.PULLUP,"pu_pulling"),
                               (Exercise.PUSHUP,"pu_up"), (Exercise.PUSHUP,"pu_descending")):
            with self.subTest(state=state):
                msg,blocked = self.message(exercise,state)
                self.assertEqual(msg,"No issue detected in visible joints")
                self.assertFalse(blocked)

    def test_unmerged_pushup_lockout_uses_existing_message_key(self):
        msg,_ = self.message(Exercise.PUSHUP,"pu_plank")
        self.assertEqual(msg,REGISTRY[Exercise.PUSHUP].mistake_messages["incomplete"])

    def test_unknown_phase_does_not_claim_good_form_or_carry_a_streak(self):
        engine = FeedbackEngine(cooldown_scale=0)
        angles = {"Left Elbow":120}
        for _ in range(2):
            engine.evaluate(Exercise.PUSHUP,angles,"pu_bottom",None)
        msg,_ = engine.evaluate(Exercise.PUSHUP,angles,"pu_top",None)
        self.assertIn("not assessed",msg)
        msg,_ = engine.evaluate(Exercise.PUSHUP,angles,"pu_bottom",None)
        self.assertEqual(msg,"No issue detected in visible joints")
        msg,_ = engine.evaluate(Exercise.PULLUP,{},"pu_top",None)
        self.assertIn("not assessed",msg)

    def test_directional_body_alignment_is_wired_to_feedback(self):
        for y,key,blocking in ((140,"hip_sag",True), (60,"hip_pike",False)):
            with self.subTest(y=y):
                kp = side_pose(y)
                angles = get_joint_angles(kp,Exercise.PUSHUP)
                engine = FeedbackEngine(cooldown_scale=0)
                for _ in range(3):
                    msg,blocked = engine.evaluate(Exercise.PUSHUP,angles,"pu_up",kp)
                self.assertEqual(msg,REGISTRY[Exercise.PUSHUP].mistake_messages[key])
                self.assertEqual(blocked,blocking)

    def test_body_measurement_mirror_and_scale_invariant(self):
        for y in (60,100,140):
            kp = side_pose(y)
            expected = get_joint_angles(kp,Exercise.PUSHUP)["Body Align"]
            visible = np.any(kp != 0,axis=1)
            mirrored = kp.copy()
            mirrored[visible,0] = 500 - mirrored[visible,0]
            moved = kp.copy()
            moved[visible] = moved[visible] * 2 + (25,50)
            for changed in (mirrored,moved):
                self.assertAlmostEqual(get_joint_angles(changed,Exercise.PUSHUP)["Body Align"],expected,places=4)

    def test_missing_or_oblique_body_is_not_measured(self):
        kp = side_pose(140)
        scores = np.ones(17)
        scores[[15,16]] = .1
        self.assertEqual(get_joint_angles(kp,Exercise.PUSHUP,scores=scores)["Body Align"],0)
        kp[[15,16]] = (110,300)
        self.assertEqual(get_joint_angles(kp,Exercise.PUSHUP)["Body Align"],0)

    def test_bent_knee_variant_does_not_receive_standard_body_rule(self):
        kp = side_pose()
        kp[[13,14]] = (250,30)
        self.assertEqual(get_joint_angles(kp,Exercise.PUSHUP)["Body Align"],0)

    def test_other_exercises_keep_existing_state_contract(self):
        msg,_ = self.message(Exercise.SQUAT,"down")
        self.assertIn("Good form",msg)
