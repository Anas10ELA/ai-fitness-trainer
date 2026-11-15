import unittest
from types import SimpleNamespace

import numpy as np

from scripts.audit_upper_body import oracle_count, replay


class UpperBodyAuditTests(unittest.TestCase):
    def test_oracle_does_not_bridge_a_missing_video_interval(self):
        names = ["pu_up", "pu_descending", "pu_bottom"]
        states = np.repeat([0,2,0], 10)
        ids = np.arange(30)
        self.assertEqual(oracle_count("pushup", names, states, ids, 10), 1)
        ids[20:] += 15
        self.assertEqual(oracle_count("pushup", names, states, ids, 10), 0)

    def test_replay_resets_context_but_keeps_completed_counts_at_gaps(self):
        class Engine:
            state_names = ["open"]
            def reset(self):
                self.calls, self.gaps = 0, 0
            def reset_window(self):
                self.gaps += 1
            def update(self, kp, infer_fps):
                self.calls += 1
                return SimpleNamespace(ready=True,state_name="open",reps=self.calls)
        engine = Engine()
        states, reps = replay(engine,np.ones((4,17,2)),np.array([0,1,4,5]),15)
        self.assertEqual(engine.gaps,1)
        self.assertEqual(reps,4)
        self.assertEqual(states.tolist(),[0,0,0,0])
