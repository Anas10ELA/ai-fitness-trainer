"""Experimental four-phase pull-up classifier; never loaded by the live engine.

This input contract uses raw pixel poses, confidence masking and a causal 15-Hz
clock. It is distinct from the bidirectional comparison normalization pipeline.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dl_engine import _ModeVoteSmoother
from offline_analysis.normalization import _timeline
from offline_analysis.segmentation import PHASE_VOCAB, segment_repetitions
from scripts.train_dl_v4 import WindowNet, build_base_matrix, build_window_matrix


VERSION = 'pullup_phase_window_v1'


@dataclass(frozen=True)
class PhaseInput:
    seconds: np.ndarray
    segments: np.ndarray
    source_rows: np.ndarray
    windows: np.ndarray
    valid_pose: np.ndarray


def build_phase_input(keypoints, scores, seconds, segments, parameters):
    t, runs = _timeline(seconds, segments)
    kp, scores = np.asarray(keypoints, float), np.asarray(scores, float)
    hz, window, threshold = parameters['target_hz'], parameters['window'], parameters['min_pose_score']
    if (kp.shape != (len(t), 17, 2) or scores.shape != (len(t), 17)
            or not np.isfinite(scores).all() or np.any(scores < 0)
            or not np.isfinite(hz) or not 0 < hz <= 60
            or not isinstance(window, int) or not 2 <= window <= 120 or not 0 < threshold <= 1):
        raise ValueError('Invalid pixel-pose sequence or phase-model parameters')
    # Stored estimator scores can exceed one. They only gate visibility here;
    # they are neither probabilities nor sample weights for model training.
    good = np.isfinite(kp).all(axis=2) & np.any(kp != 0, axis=2) & (scores >= threshold)
    masked = np.where(good[..., None], kp, 0.)
    base = build_base_matrix(masked)
    valid_pose = good[:, [5, 7, 9]].all(axis=1) | good[:, [6, 8, 10]].all(axis=1)
    times, groups, indices, windows = [], [], [], []
    for segment in np.unique(runs):
        rows = np.flatnonzero(runs == segment)
        count = int(np.floor((t[rows[-1]]-t[rows[0]]) * hz + 1e-8)) + 1
        if sum(len(s) for s in times) + count > 100000:
            raise ValueError('Phase input exceeds sample limit')
        grid = t[rows[0]] + np.arange(count) / hz
        # Keep duplicate past samples for slow sources; never look into the future.
        chosen = rows[np.clip(np.searchsorted(t[rows], grid + 1e-9, side='right') - 1, 0, len(rows)-1)]
        times.append(grid); groups.append(np.full(count, segment, int)); indices.append(chosen)
        windows.append(build_window_matrix(base[chosen], window, parameters['use_slope']))
    idx = np.concatenate(indices)
    return PhaseInput(np.concatenate(times), np.concatenate(groups), idx, np.concatenate(windows), valid_pose[idx])


def smooth_phase_predictions(predicted, segments, window):
    predicted, segments = np.asarray(predicted), np.asarray(segments)
    if (predicted.ndim != 1 or segments.shape != predicted.shape or predicted.dtype.kind not in 'iu'
            or np.any((predicted < -1) | (predicted > 3)) or not isinstance(window, int) or window < 1):
        raise ValueError('Invalid phase predictions or smoother window')
    smoother = _ModeVoteSmoother(window)
    output = []
    for i, value in enumerate(predicted):
        if i == 0 or segments[i] != segments[i-1] or value == -1:
            smoother.reset()
        output.append(-1 if value == -1 else smoother.push(int(value)))
    return np.asarray(output, dtype=int)


def decode_probabilities(batch, probabilities, parameters):
    p = np.asarray(probabilities, float)
    if (p.shape != (len(batch.seconds), 4) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or not np.allclose(p.sum(axis=1), 1., atol=1e-5)):
        raise ValueError('Need normalized four-phase probabilities')
    raw = np.where(batch.valid_pose, p.argmax(axis=1), -1)
    smooth = smooth_phase_predictions(raw, batch.segments, parameters['smooth_window'])
    reps, rejected = segment_repetitions(batch.seconds, smooth, batch.segments)
    return dict(raw_states=raw, smoothed_states=smooth, confidence=p.max(axis=1),
                complete_reps=reps, rejected_cycles=rejected)


class PullupPhaseClassifier:
    def __init__(self, checkpoint_path):
        # Load only locally generated checkpoints, never arbitrary uploaded pickle.
        checkpoint = torch.load(str(Path(checkpoint_path)), map_location='cpu', weights_only=False)
        if (checkpoint.get('version') != VERSION or checkpoint.get('production_ready') is not False
                or checkpoint.get('state_names') != list(PHASE_VOCAB['pullup'])):
            raise ValueError('Not a supported experimental unmerged pull-up checkpoint')
        self.parameters = checkpoint['parameters']
        self.mean = np.asarray(checkpoint['scaler_mean'], dtype=np.float32)
        self.std = np.asarray(checkpoint['scaler_std'], dtype=np.float32)
        n_features = 10 * (self.parameters['window'] + int(self.parameters['use_slope']))
        if (self.mean.shape != (n_features,) or self.std.shape != self.mean.shape
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std <= 0)):
            raise ValueError('Invalid phase-model scaler')
        self.model = WindowNet(n_features, 4, dropout=0.)
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.eval()
        self.metadata = {k:v for k,v in checkpoint.items() if k not in ('model_state', 'scaler_mean', 'scaler_std')}

    def probabilities(self, batch):
        x = ((batch.windows - self.mean) / self.std).astype(np.float32)
        with torch.no_grad():
            return torch.softmax(self.model(torch.from_numpy(x)), dim=1).numpy()

    def predict(self, keypoints, scores, seconds, segments):
        batch = build_phase_input(keypoints, scores, seconds, segments, self.parameters)
        probabilities = self.probabilities(batch)
        return batch, probabilities, decode_probabilities(batch, probabilities, self.parameters)
