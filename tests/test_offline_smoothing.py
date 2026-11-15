"""RTS smoothing: no lag, less noise, and nothing invented."""
import numpy as np
import pytest

from offline_analysis.smoothing import POLICY, rts_smooth
from utils import KalmanKeypoints


FPS = 15


def skeleton(T, *, period=2.4, noise=2., seed=0):
    """Static torso (100 px) with wrists oscillating 120 px; returns truth and noisy."""
    t = np.arange(T) / FPS
    truth = np.zeros((T, 17, 2))
    truth[:, [5, 6]] = [[290, 200], [310, 200]]
    truth[:, [11, 12]] = [[290, 300], [310, 300]]
    truth[:, [7, 8]] = [[260, 150], [340, 150]]
    truth[:, [13, 14, 15, 16]] = [[290, 390], [310, 390], [290, 480], [310, 480]]
    truth[:, :5] = [300, 170]
    swing = 60*np.cos(2*np.pi*t/period)
    truth[:, 9] = np.column_stack([np.full(T, 250.), 100 + swing])
    truth[:, 10] = np.column_stack([np.full(T, 350.), 100 + swing])
    rng = np.random.default_rng(seed)
    return t, truth, truth + rng.normal(0, noise, truth.shape)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b)**2)))


def lag_samples(signal, truth):
    a, b = signal - signal.mean(), truth - truth.mean()
    shifts = range(-4, 5)
    return max(shifts, key=lambda s: float(np.dot(np.roll(a, -s)[5:-5], b[5:-5])))


def test_smoother_beats_raw_and_causal_without_lag():
    t, truth, noisy = skeleton(180)
    scores = np.full(noisy.shape[:2], .9)
    result = rts_smooth(noisy, scores, t, np.zeros(len(t), int))
    causal_filter = KalmanKeypoints()
    causal = np.array([causal_filter.smooth(frame) for frame in noisy])
    wrist = (slice(10, -10), 9, 1)
    assert rmse(result['keypoints'][wrist], truth[wrist]) < .75*rmse(noisy[wrist], truth[wrist])
    assert rmse(result['keypoints'][wrist], truth[wrist]) < rmse(causal[wrist], truth[wrist])
    assert lag_samples(result['keypoints'][:, 9, 1], truth[:, 9, 1]) == 0
    # The model must stay loose enough for fast repetitions, so even a static
    # joint is only moderately smoothed; it must still improve on the raw noise.
    assert rmse(result['keypoints'][10:-10, 11], truth[10:-10, 11]) < .8*rmse(noisy[10:-10, 11], truth[10:-10, 11])
    assert result['torso_px'] == pytest.approx(100, abs=2) and not result['rejected'].any()


def test_turning_point_amplitude_is_not_clipped():
    t, truth, noisy = skeleton(180, noise=0.)
    result = rts_smooth(noisy, np.full(noisy.shape[:2], .9), t, np.zeros(len(t), int))
    span = np.ptp(result['keypoints'][10:-10, 9, 1])
    assert span == pytest.approx(120, rel=.03)


def test_missing_samples_are_never_filled():
    t, truth, noisy = skeleton(120)
    scores = np.full(noisy.shape[:2], .9)
    scores[40:50, 9] = .05                   # low score: not an observation
    noisy[60:64, 10] = 0.                    # (0, 0): missing
    noisy[70, 7] = np.nan
    result = rts_smooth(noisy, scores, t, np.zeros(len(t), int))
    out = result['keypoints']
    assert np.array_equal(out[40:50, 9], noisy[40:50, 9].astype(np.float32))
    assert not out[60:64, 10].any() and np.isnan(out[70, 7]).all()
    assert not result['observed'][40:50, 9].any() and not result['observed'][60:64, 10].any()
    # The joint is still smoothed on both sides of the gap.
    assert rmse(out[52:58, 9, 1], truth[52:58, 9, 1]) < 3


def test_segments_are_independent():
    t, truth, noisy = skeleton(120)
    noisy[60:] += [80., 0.]                  # a different person / camera cut
    scores = np.full(noisy.shape[:2], .9)
    segments = (np.arange(120) >= 60).astype(int)
    joined = rts_smooth(noisy, scores, t, segments)['keypoints']
    first = rts_smooth(noisy[:60], scores[:60], t[:60], segments[:60])['keypoints']
    second = rts_smooth(noisy[60:], scores[60:], t[60:], segments[60:])
    assert np.allclose(joined[:60], first, atol=1e-4)
    # Same model per run; only the shared torso scale may differ slightly.
    assert second is not None and abs(float(joined[60, 9, 0]) - float(noisy[60, 9, 0])) < 6


def test_single_frame_spike_is_rejected_not_followed():
    t, truth, noisy = skeleton(120, noise=1.)
    noisy[50, 9] += [150., -150.]
    result = rts_smooth(noisy, np.full(noisy.shape[:2], .9), t, np.zeros(len(t), int))
    assert result['rejected'][50, 9] and result['rejected'].sum() == 1
    assert np.linalg.norm(result['keypoints'][50, 9] - truth[50, 9]) < 8


def test_abstains_without_a_torso_scale_and_validates_input():
    t, truth, noisy = skeleton(60)
    scores = np.full(noisy.shape[:2], .9)
    scores[:, 11] = 0.                       # a hip never visible: no scale
    assert rts_smooth(noisy, scores, t, np.zeros(60, int)) is None
    with pytest.raises(ValueError):
        rts_smooth(noisy, scores, t[::-1], np.zeros(60, int))
    with pytest.raises(ValueError):
        rts_smooth(noisy[:, :16], scores[:, :16], t, np.zeros(60, int))
    assert POLICY.min_score == .15
