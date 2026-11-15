"""Live per-rep form feedback using the SAME validated checks as video upload.

The live camera cannot see the future, so form is judged after each rep, not
during it: frames are buffered, and when the live rep counter completes a rep
the frames of that rep are judged exactly like an uploaded rep (two-pass RTS
over the buffered rep, side-view gate, form_norms.rep_features + check_rep
against the installed norms). The verdict then holds until the next rep, which
is also the rest window in which voice_scheduler may speak a correction.

Only exercises with validated norms are judged (push-ups, side view). For any
other exercise the coach is disabled and the caller keeps its old feedback.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from offline_analysis.form_norms import (CHECKS, ISSUE_LABELS, NEAR, NORMS_PATH, POLICY, check_rep,
                                         load_norms, near_side, rep_features, shoulder_ratio)
from offline_analysis.smoothing import rts_smooth

# Short, stable phrases: shown on the HUD and spoken. Stable text lets the voice
# scheduler suppress repeats; the detailed numbers stay in LiveVerdict.details.
CUES = {
    'depth': 'Go lower: chest closer to the floor',
    'lockout': 'Straighten your arms fully at the top',
    'hip_sag': 'Hips sagging: brace your core',
    'hip_pike': 'Hips too high: bring them in line',
}
GOOD = 'Good form'                       # contains "good form": the voice scheduler treats it as no issue
NOT_ASSESSED = 'Form not assessed'       # likewise


@dataclass
class LiveVerdict:
    status: str                          # waiting / within_correct_range / issues_found / not_assessed / view_not_side / tracking_unreliable / disabled
    message: str = ''
    rep: int = 0
    issues: List[str] = field(default_factory=list)
    side: Optional[str] = None
    joint_codes: Dict[str, int] = field(default_factory=dict)   # 'elbow' / 'hip' -> 0 green, 2 red
    details: Optional[dict] = None


class LiveFormCoach:
    """count_reps=True: push-ups are counted HERE with the validated upload segmenter
    (pushup_phases on a sliding buffer), because the live DLEngine counter missed
    51 of 80 reps on the labelled side-view clips (scripts/replay_live_form.py).
    count_reps=False: judge on the caller's rep count instead.
    """

    def __init__(self, exercise: str, *, norms_path=None, policy=POLICY,
                 buffer_sec: float = 8.0, max_rep_sec: float = 4.0, count_reps: bool = True,
                 segment_every: int = 5) -> None:
        self.exercise, self.policy = exercise, policy
        self.buffer_sec, self.max_rep_sec = buffer_sec, max_rep_sec
        self.count_reps = count_reps
        # Segmenting the 8 s buffer (RTS + valleys + posture) costs ~24 ms, too much
        # for every frame of a 30 fps loop; every 5th frame adds <= 0.17 s latency.
        self.segment_every = max(1, int(segment_every))
        self.norms, self.reason = None, ''
        if exercise != 'pushup':
            self.reason = 'no validated form checks for this exercise'
        else:
            try:
                self.norms = load_norms(norms_path or NORMS_PATH)
            except (OSError, ValueError, KeyError):
                self.reason = 'push-up norms are not installed'
        self.reset()

    @property
    def enabled(self) -> bool:
        return self.norms is not None

    def reset(self) -> None:
        self._buffer: deque = deque()
        self._reps: Optional[int] = None
        self._last_done: Optional[float] = None
        self.reps = 0                                     # own count (count_reps=True)
        self._frames = 0
        self._last_turn = -np.inf
        self.history: List[dict] = []                     # one entry per judged / counted rep
        self.verdict = LiveVerdict(status='waiting' if self.enabled else 'disabled',
                                   message='' if self.enabled else '')

    def observe(self, now: float, keypoints, scores, reps: Optional[int] = None) -> LiveVerdict:
        """Call once per new pose. Returns the verdict of the last completed rep."""
        if not self.enabled:
            return self.verdict
        if self.count_reps:
            self._append(now, keypoints, scores)
            self._frames += 1
            if self._frames % self.segment_every:
                return self.verdict
            for rows in self._new_reps():
                self.reps += 1
                samples = [self._buffer[i] for i in rows]
                self.verdict = self._judge(samples, self.reps)
                self._record(self.verdict, samples[-1][0] if samples else now)
            return self.verdict
        if keypoints is not None and scores is not None:
            kp = np.asarray(keypoints, dtype=np.float64)
            sc = np.asarray(scores, dtype=np.float64)
            if kp.shape == (17, 2) and sc.shape == (17,):
                if not self._buffer or now > self._buffer[-1][0]:
                    self._buffer.append((float(now), kp.copy(), np.clip(np.nan_to_num(sc), 0, 1)))
        while self._buffer and now - self._buffer[0][0] > self.buffer_sec:
            self._buffer.popleft()
        if self._reps is None or reps < self._reps:          # first frame, or the count was reset
            self._reps, self._last_done = reps, now
            return self.verdict
        if reps > self._reps:
            start = max(self._last_done if self._last_done is not None else -np.inf, now - self.max_rep_sec)
            samples = [s for s in self._buffer if s[0] >= start]
            self.verdict = self._judge(samples, reps)
            self._record(self.verdict, now)
            self._reps, self._last_done = reps, now
        return self.verdict

    JUDGED = ('within_correct_range', 'issues_found', 'partly_within_correct_range')

    def summary(self) -> dict:
        """Session report: counts, verdicts by kind, issues by type, and every rep."""
        judged = [e for e in self.history if e['status'] in self.JUDGED]
        within = sum(not e['issues'] for e in judged)
        issues = Counter(i for e in judged for i in e['issues'])
        return dict(exercise=self.exercise, enabled=self.enabled, reps=self.reps if self.count_reps else len(self.history),
                    judged=len(judged), within_correct_range=within, with_issues=len(judged) - within,
                    issue_counts=dict(issues.most_common()), issue_labels={k: ISSUE_LABELS[k] for k in issues},
                    not_judged=dict(Counter(e['status'] for e in self.history if e['status'] not in self.JUDGED)),
                    reps_detail=list(self.history),
                    note=('Push-up form checked against correct-form norms from a public dataset, side view; '
                          'a 2D estimate, not a coach or medical assessment.'))

    def _record(self, verdict: LiveVerdict, at: float) -> None:
        self.history.append(dict(rep=verdict.rep, at_sec=round(float(at), 2), status=verdict.status,
                                 issues=list(verdict.issues), message=verdict.message))

    # ── internals ─────────────────────────────────────────────────────────────
    def _append(self, now, keypoints, scores) -> None:
        if keypoints is not None and scores is not None:
            kp = np.asarray(keypoints, dtype=np.float64)
            sc = np.asarray(scores, dtype=np.float64)
            if kp.shape == (17, 2) and sc.shape == (17,) and (not self._buffer or now > self._buffer[-1][0]):
                self._buffer.append((float(now), kp.copy(), np.clip(np.nan_to_num(sc), 0, 1)))
        while self._buffer and now - self._buffer[0][0] > self.buffer_sec:
            self._buffer.popleft()

    def _new_reps(self):
        """Buffer rows of reps completed since the last call (upload segmenter, same gates)."""
        from offline_analysis.pushup_phases import hands_planted_gate, posture_gate, pushup_phases
        from offline_analysis.segmentation import segment_repetitions
        if len(self._buffer) < 2 * self.policy.min_samples:
            return []
        t = np.array([s[0] for s in self._buffer])
        kp = np.stack([s[1] for s in self._buffer])
        sc = np.stack([s[2] for s in self._buffer])
        segments = np.zeros(len(t), dtype=np.int64)
        # Segment on RTS-smoothed keypoints, as uploads do. On the raw live
        # keypoints the segmenter split noisy reps into extra valleys (clip 003:
        # 18 cycles raw vs 12 smoothed). Near 'now' RTS is only forward-filtered,
        # which is acceptable: a rep is counted after its end has passed.
        smoothed = rts_smooth(kp, sc, t, segments)
        if smoothed is not None:
            kp = smoothed['keypoints'].astype(np.float64)
        phases = pushup_phases(kp, sc, t, segments)
        reps, _ = segment_repetitions(t, phases['states'], segments)
        reps, _, _ = posture_gate(kp, sc, reps, phases['side'])
        # Arms bending while standing (waving, curling) are not push-ups: the hands must
        # stay planted below the shoulders while the body moves (the live app counted these).
        reps, _ = hands_planted_gate(kp, sc, reps, phases['side'])
        # Identify a rep by its bottom (turn) time. Its END moves while the buffer
        # slides (the top reference keeps rising as the arms extend), so an end-time
        # test counted the same rep repeatedly: 212 reps for 80 on the replay.
        from offline_analysis.pushup_phases import POLICY as PHASES
        fresh = []
        for r in reps:
            # The posture gate compares the frames BEFORE a rep with those AFTER it.
            # Live, the after-frames arrive later: wait for them (posture_window
            # samples, ~0.1-0.2 s), or a kneel / get-up passes as 'unverified'.
            if r.end + PHASES.posture_window > len(t) - 1:
                continue
            if t[r.turn] > self._last_turn + PHASES.min_valley_gap_sec:
                fresh.append(r)
                self._last_turn = t[r.turn]
        return [np.arange(r.start, r.end + 1) for r in fresh]

    def _judge(self, samples, rep: int) -> LiveVerdict:
        if len(samples) < self.policy.min_samples:
            return LiveVerdict('not_assessed', f'{NOT_ASSESSED}: too few frames for rep {rep}', rep)
        t = np.array([s[0] for s in samples])
        kp = np.stack([s[1] for s in samples])
        sc = np.stack([s[2] for s in samples])
        raw = kp
        smoothed = rts_smooth(kp, sc, t, np.zeros(len(t), dtype=np.int64))
        if smoothed is not None:
            kp = smoothed['keypoints'].astype(np.float64)
        ratio = shoulder_ratio(kp, sc, self.policy)
        if ratio is None or ratio > self.policy.max_shoulder_ratio:
            return LiveVerdict('view_not_side', f'{NOT_ASSESSED}: turn side-on to the camera', rep,
                               details=dict(shoulder_ratio=ratio))
        side = near_side(sc)
        # Same motion limits as uploads (tracking_quality.py): any impossible arm or
        # body jump inside this rep means the keypoints are not the athlete's.
        from offline_analysis.tracking_quality import POLICY as TRACKING, tracking_quality
        from dataclasses import replace
        arm = 'left' if sc[:, [5, 7, 9]].mean() >= sc[:, [6, 8, 10]].mean() else 'right'
        # Smoothed (as uploads) OR raw: RTS gates a short spike (a 2-frame body jump),
        # and the raw keypoints miss sustained mis-tracking that RTS turns into jumps.
        # Replay: 4 reps of clip 003 and 1 of 002 refused, none on the five good side clips.
        policy = replace(TRACKING, min_steps=1)
        checks = [tracking_quality(kp, sc, t, arm, policy=policy), tracking_quality(raw, sc, t, arm, policy=policy)]
        tracking = next((c for c in checks if c['status'] == 'unreliable'), checks[0])
        if tracking['status'] == 'unreliable':
            return LiveVerdict('tracking_unreliable', f'{NOT_ASSESSED}: tracking unstable in rep {rep}', rep,
                               details=dict(tracking=tracking))
        features = rep_features(kp, sc, np.arange(len(t)), side, self.policy)
        verdict = check_rep(features, self.norms, self.policy)
        status = {c['check']: c['status'] for c in verdict['checks']}
        codes = {}
        for joint, names in (('elbow', ('depth', 'lockout')), ('hip', ('hip_sag', 'hip_pike'))):
            states = [status.get(n) for n in names]
            if 'outside_correct_range' in states:
                codes[joint] = 2
            elif 'within_correct_range' in states:
                codes[joint] = 0
        if verdict['issues']:
            message = CUES[verdict['issues'][0]]
        elif verdict['status'] == 'not_assessed':
            message = f'{NOT_ASSESSED}: joints hidden in rep {rep}'
        else:
            message = f'{GOOD} (rep {rep})'
        return LiveVerdict(verdict['status'], message, rep, list(verdict['issues']), side, codes,
                           details=dict(checks=verdict['checks'], frames=len(t), shoulder_ratio=ratio,
                                        issue_labels=[ISSUE_LABELS[i] for i in verdict['issues']]))


def joint_triplets(side: str) -> Dict[str, Tuple[int, int, int]]:
    shoulder, elbow, wrist, hip, knee, _ = NEAR[side]
    return {'elbow': (elbow, shoulder, wrist), 'hip': (hip, shoulder, knee)}


def draw_verdict(frame, keypoints, scores, verdict: LiveVerdict, min_score: float = .3) -> None:
    """Colour the judged joints on the live frame (green = within range, red = outside)."""
    if not verdict.joint_codes or verdict.side is None or keypoints is None:
        return
    from scripts.render_pullup_phase_replay import draw_joint_bands
    kp = np.asarray(keypoints, dtype=np.float64)
    sc = np.zeros(17) if scores is None else np.asarray(scores, dtype=np.float64)
    good = (np.isfinite(kp).all(axis=1) & np.any(kp != 0, axis=1) & (sc >= min_score))
    triplets = joint_triplets(verdict.side)
    names = [n for n in ('elbow', 'hip') if n in verdict.joint_codes]
    codes = np.array([verdict.joint_codes[n] for n in names], dtype=np.int8)
    draw_joint_bands(frame, kp, good, codes, verdict.side, joints=[[triplets[n]] for n in names])
