"""Live pull-up counting with the upload method (phase model + set detector)."""
from pathlib import Path

import numpy as np
import pytest

from live_pullup import CHECKPOINT, LivePullupCounter

REVIEW = Path(__file__).resolve().parents[1]/'results/uploaded_reviews/retest_pullup_20261117/pose.npz'


def test_missing_model_disables_the_counter_without_failing(tmp_path):
    counter = LivePullupCounter(checkpoint=tmp_path/'absent.pt')
    assert not counter.enabled and 'unavailable' in counter.reason
    assert counter.observe(0., np.zeros((17, 2)), np.ones(17)) == 0


@pytest.mark.skipif(not CHECKPOINT.exists() or not REVIEW.exists(),
                    reason='needs the local pull-up model and the owner clip (not in the repository)')
def test_owner_clip_counts_five_reps_at_the_right_times():
    """6 Nov owner clip: 5 reps confirmed by eye; the old live counter said 9."""
    with np.load(REVIEW) as z:
        kp, sc, ids = z['keypoints'], z['scores'], z['frame_ids']
    counter = LivePullupCounter()
    for k, s, i in zip(kp, sc, ids):
        counter.observe(i / 15., k, s)
    assert counter.reps == 5
    assert all(a < b for a, b in zip(counter.rep_times, counter.rep_times[1:]))
    assert counter.rep_times[-1] < 10.                 # nothing counted after the set (hanging, walking)
    counter.reset()
    assert counter.reps == 0 and counter.rep_times == []
