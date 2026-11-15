import unittest

import numpy as np

from scripts.render_pullup_phase_replay import active_sample


class ReplayClockTests(unittest.TestCase):
    def test_no_future_prediction(self):
        self.assertIsNone(active_sample(np.array([.1, .2]), .05, .1))
        self.assertEqual(active_sample(np.array([.1, .2]), .19, .1), 0)

    def test_gap_or_end_does_not_hold_stale_phase(self):
        self.assertIsNone(active_sample(np.array([0., 1.]), .5, .1))
        self.assertIsNone(active_sample(np.array([0., 1.]), 1.2, .1))

    def test_exact_boundary_is_current(self):
        self.assertEqual(active_sample(np.array([0., .1, .2]), .2, .1), 2)


if __name__ == '__main__':
    unittest.main()
