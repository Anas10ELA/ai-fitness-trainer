"""Causal, experimental pull-up set lifecycle over model poses and phases.

Geometry is evidence of arm posture, NOT proof of contact with a bar. The
controller can later consume a trained activity head through the same contract.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class SessionConfig:
    ready_sec: float = .4
    start_sec: float = .12
    release_sec: float = .6
    rest_sec: float = 2.
    max_gap_sec: float = .25
    min_score: float = .3
    overhead_margin: float = .05
    released_margin: float = .15

    def __post_init__(self):
        values = vars(self)
        if any(not math.isfinite(v) or v <= 0 for v in values.values()):
            raise ValueError('Session settings must be finite and positive')
        if self.min_score > 1:
            raise ValueError('Visibility threshold must be <= 1')


def arm_posture(keypoints, scores, config=None):
    """COCO17 upright-image evidence: overhead / released / neutral / unknown.

    Both wrists, elbows, shoulders and hips must be observed. Neutral geometry
    is visible but inconclusive, unlike missing evidence. Raw scores may exceed 1.
    """
    c = config or SessionConfig()
    kp, sc = np.asarray(keypoints, float), np.asarray(scores, float)
    if kp.shape != (17, 2) or sc.shape != (17,):
        raise ValueError('Expected COCO17 pixels and scores')
    ids = [5, 6, 7, 8, 9, 10, 11, 12]
    good = (np.isfinite(kp[ids]).all(1) & np.isfinite(sc[ids])
            & (sc[ids] >= c.min_score) & np.any(kp[ids] != 0, axis=1))
    if not good.all():
        return 'unknown'
    shoulders, hips = kp[[5, 6]].mean(0), kp[[11, 12]].mean(0)
    scale = float(np.linalg.norm(hips-shoulders))
    if scale <= 1e-6 or hips[1]-shoulders[1] < .5*scale:
        return 'unknown'
    elevation = (kp[[5, 6], 1]-kp[[9, 10], 1])/scale
    if np.all(elevation >= c.overhead_margin):
        return 'overhead'
    forearm = (kp[[7, 8], 1]-kp[[9, 10], 1])/scale
    if np.all(elevation <= -c.released_margin) and np.all(forearm <= -c.released_margin):
        return 'released'
    return 'neutral'


@dataclass(frozen=True)
class SessionResult:
    state: str
    set_id: int
    epoch: int
    allow_counting: bool
    allow_feedback: bool
    reason: str
    events: tuple


class PullupSessionDetector:
    """O(1) state; update once per fresh, time-ordered observation.

    A caller MUST clear motion context when epoch changes, and must retain
    completed counts separately. Reconnection never joins an unfinished rep.
    """
    def __init__(self, config=None):
        self.config = config or SessionConfig()
        self.state = 'idle'
        self.set_id = 0
        self.epoch = 0
        self.last_time = None
        self.track_id = None
        self.started = False
        self.reacquire = False
        self.allowed = False
        self.ready_since = self.move_since = self.release_since = self.rest_since = None

    def _clear_timers(self):
        self.ready_since = self.move_since = self.release_since = self.rest_since = None

    def _result(self, allowed, reason, events):
        if self.allowed and not allowed:
            self.epoch += 1
        self.allowed = allowed
        return SessionResult(self.state, self.set_id, self.epoch, allowed,
                             allowed and self.state == 'active', reason, tuple(events))

    def update(self, seconds, phase, posture, *, track_id=0, tracking=True):
        if not math.isfinite(seconds) or seconds < 0 or (self.last_time is not None and seconds <= self.last_time):
            raise ValueError('Observation times must be finite, nonnegative and strictly increasing')
        if not isinstance(phase, (int, np.integer)) or phase not in (-1, 0, 1, 2, 3):
            raise ValueError('Expected unmerged phase -1,0,1,2,3')
        if posture not in ('overhead', 'released', 'neutral', 'unknown'):
            raise ValueError('Invalid arm-posture evidence')
        if not isinstance(track_id, (int, np.integer)) or track_id < 0:
            raise ValueError('Invalid track ID')
        c = self.config
        events = []
        def event(kind, **extra):
            events.append(dict(kind=kind, seconds=float(seconds), set_id=self.set_id, **extra))
        changed = self.track_id is not None and self.track_id != track_id
        gap = self.last_time is not None and seconds-self.last_time > c.max_gap_sec + 1e-9
        self.last_time, self.track_id = seconds, track_id
        if changed:
            if self.started:
                event('set_interrupted', reason='identity_changed')
            self.started = self.reacquire = False
            self.state = 'idle'
            self._clear_timers()
            self.epoch += 1
            return self._result(False, 'identity_changed', events)
        # Missing evidence is never a release or end signal.
        if not tracking or posture == 'unknown' or phase == -1 or gap:
            self._clear_timers()
            self.state = 'paused' if self.started else ('ended' if self.state == 'ended' else 'idle')
            self.reacquire = self.started
            return self._result(False, 'time_gap' if gap else 'insufficient_evidence', events)
        if posture == 'released':
            self.ready_since = self.move_since = self.rest_since = None
            if self.release_since is None:
                self.release_since = seconds
            if self.started:
                self.state, self.reacquire = 'paused', True
                if seconds-self.release_since >= c.release_sec - 1e-9:
                    event('set_ended', evidence_since=float(self.release_since), reason='sustained_arms_lowered')
                    self.state, self.started, self.reacquire = 'ended', False, False
            elif self.state != 'ended':
                self.state = 'idle'
            return self._result(False, 'release_candidate' if self.started else 'outside_set', events)
        self.release_since = None
        if not self.started:
            if self.state != 'ready':
                if phase != 0 or posture != 'overhead':
                    self.ready_since = None
                    return self._result(False, 'waiting_for_hanging', events)
                if self.ready_since is None:
                    self.ready_since = seconds
                if seconds-self.ready_since < c.ready_sec - 1e-9:
                    return self._result(False, 'confirming_ready', events)
                self.state = 'ready'
                self.set_id += 1
                self.epoch += 1
                event('set_ready')
            if phase == 1:
                if self.move_since is None:
                    self.move_since = seconds
                if seconds-self.move_since >= c.start_sec - 1e-9:
                    self.state, self.started = 'active', True
                    event('set_started', evidence_since=float(self.move_since))
            else:
                self.move_since = None
            if not self.started and phase in (2, 3):
                return self._result(False, 'movement_not_confirmed', events)
            return self._result(True, 'armed', events)
        if self.reacquire:
            if phase != 0 or posture != 'overhead':
                self.ready_since = None
                return self._result(False, 'waiting_for_safe_reentry', events)
            if self.ready_since is None:
                self.ready_since = seconds
            if seconds-self.ready_since < c.ready_sec - 1e-9:
                return self._result(False, 'confirming_reentry', events)
            self.reacquire, self.state = False, 'active'
            event('set_resumed')
        if phase == 0:
            if self.rest_since is None:
                self.rest_since = seconds
            if seconds-self.rest_since >= c.rest_sec - 1e-9:
                self.state = 'paused'
        else:
            self.rest_since = None
            if self.state == 'paused':
                event('set_resumed')
            self.state = 'active'
        return self._result(True, 'hanging_rest' if self.state == 'paused' else 'in_set', events)
