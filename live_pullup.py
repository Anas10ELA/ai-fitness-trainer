"""Live pull-up counting with the SAME method as video upload.

Uploads count pull-ups with the four-phase classifier (offline_analysis/phase_model.py,
results/pullup_phase_v1/model.pt), mode smoothing, the set detector (hanging with the
arms overhead starts a set, letting go ends it; offline_analysis/pullup_session.py) and
segment_repetitions. Every one of those steps only looks at the past, so the live app runs
them on a sliding buffer, exactly as live_form.py does for push-ups.

Why: the old live counter (DLEngine) counted 9 reps on a 5-rep clip: 2 while still
hanging after the set and 2 while walking towards the camera. The upload method counted
5 on the same clip, at the right times.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT/'results/pullup_phase_v1/model.pt'


class LivePullupCounter:
    """observe() once per pose; .reps is the count of complete reps inside a set."""

    def __init__(self, checkpoint=None, *, buffer_sec: float = 12., segment_every: int = 5,
                 min_turn_gap_sec: float = .5) -> None:
        self.buffer_sec, self.segment_every = buffer_sec, max(1, int(segment_every))
        self.min_turn_gap_sec = min_turn_gap_sec
        self.model, self.reason = None, ''
        try:
            from offline_analysis.phase_model import PullupPhaseClassifier
            self.model = PullupPhaseClassifier(checkpoint or CHECKPOINT)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            self.reason = f'pull-up phase model unavailable: {error}'
        self.reset()

    @property
    def enabled(self) -> bool:
        return self.model is not None

    def reset(self) -> None:
        self._buffer: deque = deque()
        self._frames = 0
        self._last_turn = -np.inf
        self.reps = 0
        self.rep_times: list = []

    def observe(self, now: float, keypoints, scores) -> int:
        if not self.enabled:
            return self.reps
        if keypoints is not None and scores is not None:
            kp = np.asarray(keypoints, dtype=np.float64)
            sc = np.asarray(scores, dtype=np.float64)
            if kp.shape == (17, 2) and sc.shape == (17,) and (not self._buffer or now > self._buffer[-1][0]):
                self._buffer.append((float(now), kp.copy(), np.clip(np.nan_to_num(sc), 0, None)))
        while self._buffer and now - self._buffer[0][0] > self.buffer_sec:
            self._buffer.popleft()
        self._frames += 1
        if self._frames % self.segment_every == 0:
            for turn in self._new_turns():
                self.reps += 1
                self.rep_times.append(turn)
        return self.reps

    def _new_turns(self):
        """Turn times of reps completed since the last call (upload method, same gates)."""
        from offline_analysis.pullup_session import PullupSessionDetector, SessionConfig, arm_posture
        from offline_analysis.segmentation import segment_repetitions
        if len(self._buffer) < 10:
            return []
        t = np.array([s[0] for s in self._buffer])
        kp = np.stack([s[1] for s in self._buffer]).astype(np.float64)
        sc = np.stack([s[2] for s in self._buffer]).astype(np.float64)
        kp = np.nan_to_num(kp)
        try:
            batch, _, decoded = self.model.predict(kp, sc, t, np.zeros(len(t), dtype=np.int64))
        except ValueError:
            return []
        config = SessionConfig()
        detector = PullupSessionDetector(config)
        times, phases = batch.seconds, decoded['smoothed_states']
        allowed, epochs = [], []
        for i, (now, row, phase) in enumerate(zip(times, batch.source_rows, phases)):
            posture = arm_posture(kp[row], sc[row], config)
            result = detector.update(float(now), int(phase), posture, tracking=True)
            allowed.append(result.allow_counting); epochs.append(result.epoch)
        gated = np.where(allowed, phases, -1)
        reps, _ = segment_repetitions(times, gated, np.asarray(epochs))
        fresh = []
        for r in reps:
            if r.end >= len(times) - 2:                  # wait until the rep has visibly ended
                continue
            turn = float(times[r.turn])
            if turn > self._last_turn + self.min_turn_gap_sec:
                fresh.append(turn)
                self._last_turn = turn
        return fresh
