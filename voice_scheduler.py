"""Live voice coaching: decide WHAT to say and WHEN, so speech never fights the reps.

Three problems a naive "speak every message" loop has:
  1. Overlap: a new cue starts while the previous one is still playing.
  2. Stale advice: "go deeper" spoken two reps after the shallow rep.
  3. Count vs. correction: the rep count and a form cue collide at the same instant.

Rules implemented here (all times on one monotonic clock, in seconds):
  * One voice at a time. Only a SAFETY cue may interrupt speech in progress.
  * Every cue has a time-to-live; an expired cue is dropped, never spoken late.
  * FORM cues start only in a rest window: just after a rep completes, during a
    timed hold, or when the athlete has paused. Never mid-effort.
  * When a rep completes with a FORM cue waiting, the correction is spoken and
    that rep's count is skipped (the count stays on screen).
  * Only the newest count survives; the same form message is not repeated
    inside `repeat_gap_sec`.

CueScheduler is pure logic (no audio, no clock of its own) and fully tested.
LiveVoiceCoach turns per-frame session state into cues. Speakers are swappable.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional

log = logging.getLogger(__name__)


class CueKind(IntEnum):
    SAFETY = 0     # blocks the rep; may interrupt
    FORM = 1       # correction; rest window only
    COUNT = 2      # rep number
    HOLD = 3       # elapsed seconds of a timed exercise


@dataclass(frozen=True)
class VoicePolicy:
    ttl_sec: tuple = (4.0, 6.0, 0.9, 1.5)          # indexed by CueKind
    min_gap_sec: float = 0.35                      # silence between two cues
    repeat_gap_sec: float = 10.0                   # same form/safety message again
    rest_after_rep_sec: float = 1.2                # rest window after a completed rep
    idle_rest_sec: float = 2.5                     # no rep for this long = paused
    words_per_sec: float = 2.6                     # speech-length estimate
    speech_overhead_sec: float = 0.3
    hold_every_sec: int = 10
    max_form_cues_per_min: int = 6


POLICY = VoicePolicy()


@dataclass(frozen=True)
class Cue:
    kind: CueKind
    text: str
    key: str
    created: float
    expires: float
    interrupt: bool = False


def spoken_text(message: str) -> str:
    """Screen message -> something a synthesiser can read on one line."""
    text = message.replace("—", ", ").replace("–", ", ").replace("°", " degrees")
    text = re.sub(r"[^\x20-\x7E]", " ", text)          # symbols such as the warning sign
    return re.sub(r"\s+", " ", text).strip(" ,")


def estimate_seconds(text: str, policy: VoicePolicy = POLICY) -> float:
    return len(text.split()) / policy.words_per_sec + policy.speech_overhead_sec


class CueScheduler:
    def __init__(self, policy: VoicePolicy = POLICY) -> None:
        self.policy = policy
        self._pending: List[Cue] = []
        self._busy_until = -1e9
        self._last_spoken: Dict[str, float] = {}
        self._form_times: List[float] = []
        self.dropped: Dict[str, int] = {"expired": 0, "repeat": 0, "superseded": 0, "rate_limit": 0}

    # ── Input ────────────────────────────────────────────────────────────────
    def offer(self, kind: CueKind, text: str, now: float, key: Optional[str] = None) -> bool:
        text = spoken_text(text)
        if not text:
            return False
        key = key or f"{kind.name}:{text}"
        if kind in (CueKind.SAFETY, CueKind.FORM):
            if now - self._last_spoken.get(key, -1e9) < self.policy.repeat_gap_sec or any(
                    c.key == key for c in self._pending):
                self.dropped["repeat"] += 1
                return False
        else:
            # A newer count/hold replaces an older one that was never spoken.
            before = len(self._pending)
            self._pending = [c for c in self._pending if c.kind != kind]
            self.dropped["superseded"] += before - len(self._pending)
        self._pending.append(Cue(kind, text, key, now, now + self.policy.ttl_sec[kind]))
        return True

    def block(self, now: float, seconds: float) -> None:
        """Something else is speaking (the setup instructions): stay silent."""
        self._busy_until = max(self._busy_until, now + max(0.0, seconds))

    def clear(self) -> None:
        self._pending.clear()

    def has_pending(self, kind: CueKind) -> bool:
        return any(c.kind == kind for c in self._pending)

    def drop(self, kind: CueKind) -> None:
        before = len(self._pending)
        self._pending = [c for c in self._pending if c.kind != kind]
        self.dropped["superseded"] += before - len(self._pending)

    # ── Output ───────────────────────────────────────────────────────────────
    def next(self, now: float, *, at_rest: bool) -> Optional[Cue]:
        alive = [c for c in self._pending if c.expires >= now]
        self.dropped["expired"] += len(self._pending) - len(alive)
        self._pending = alive
        if not alive:
            return None
        speaking = now < self._busy_until
        waiting = now < self._busy_until + self.policy.min_gap_sec
        self._form_times = [t for t in self._form_times if now - t < 60.0]
        for cue in sorted(alive, key=lambda c: (c.kind, c.created)):
            if cue.kind == CueKind.SAFETY:
                return self._speak(cue, now, interrupt=speaking)
            if waiting:
                return None                     # lower kinds never interrupt or crowd
            if cue.kind == CueKind.FORM:
                if not at_rest:
                    continue                    # keep it for the next rest window
                if len(self._form_times) >= self.policy.max_form_cues_per_min:
                    self._pending.remove(cue)
                    self.dropped["rate_limit"] += 1
                    continue
            return self._speak(cue, now, interrupt=False)
        return None

    def _speak(self, cue: Cue, now: float, *, interrupt: bool) -> Cue:
        self._pending.remove(cue)
        self._busy_until = now + estimate_seconds(cue.text, self.policy)
        self._last_spoken[cue.key] = now
        if cue.kind in (CueKind.SAFETY, CueKind.FORM):
            self._form_times.append(now)
        return Cue(cue.kind, cue.text, cue.key, cue.created, cue.expires, interrupt)


# Messages the feedback engine shows when there is nothing to correct.
_NOT_AN_ISSUE = ("good form", "no issue detected", "form not assessed")


class LiveVoiceCoach:
    """Per-frame session state -> scheduled speech. Safe to call every frame."""

    def __init__(self, speaker=None, policy: VoicePolicy = POLICY, enabled: bool = True) -> None:
        self.policy = policy
        self.scheduler = CueScheduler(policy)
        self.speaker = speaker if enabled else None
        self.spoken: List[Cue] = []                 # history, for tests and the session log
        self.reset(0.0)

    def reset(self, now: float, *, instruction_text: str = "") -> None:
        self.scheduler.clear()
        self._reps: Optional[int] = None
        self._rep_done_at = -1e9          # a real completed rep opens the rest window
        self._activity_at = now           # last rep or session start, for the idle test
        self._last_msg = ""
        self._hold_mark = 0
        if instruction_text:
            self.scheduler.block(now, estimate_seconds(instruction_text, self.policy))

    def observe(self, now: float, *, reps: int, form_msg: str, rep_blocked: bool,
                is_timed: bool = False, hold_seconds: float = 0.0) -> Optional[Cue]:
        rep_done = self._reps is not None and reps > self._reps
        if self._reps is None or reps < self._reps:          # first frame, or the count was reset
            self._reps = reps
        issue = bool(form_msg) and not any(s in form_msg.lower() for s in _NOT_AN_ISSUE)
        if issue and form_msg != self._last_msg:
            self.scheduler.offer(CueKind.SAFETY if rep_blocked else CueKind.FORM, form_msg, now)
        self._last_msg = form_msg if issue else ""
        if rep_done:
            self._reps, self._rep_done_at, self._activity_at = reps, now, now
            # The correction wins the rest window; the number stays on screen.
            if not (self.scheduler.has_pending(CueKind.FORM) or self.scheduler.has_pending(CueKind.SAFETY)):
                self.scheduler.offer(CueKind.COUNT, str(reps), now)
        if is_timed:
            mark = int(hold_seconds // self.policy.hold_every_sec)
            if mark > self._hold_mark:
                self.scheduler.offer(CueKind.HOLD, f"{mark*self.policy.hold_every_sec} seconds", now)
            self._hold_mark = mark
        at_rest = (is_timed or now - self._rep_done_at <= self.policy.rest_after_rep_sec
                   or now - self._activity_at >= self.policy.idle_rest_sec)
        cue = self.scheduler.next(now, at_rest=at_rest)
        if cue is not None:
            self.spoken.append(cue)
            if self.speaker is not None:
                self.speaker.say(cue.text, interrupt=cue.interrupt)
        return cue

    def close(self) -> None:
        if self.speaker is not None:
            self.speaker.close()


class SapiSpeaker:
    """One long-lived Windows Speech process fed over stdin.

    Starting PowerShell per utterance costs about a second, which is useless
    for a rep count. Lines are 'S|text' (queue) or 'X|text' (cancel, then say).
    Any failure disables speech quietly: the workout must never stall on audio.
    """

    _SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = 1; $s.Volume = 100
try { $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::NotSet,
      [System.Speech.Synthesis.VoiceAge]::Adult, 0,
      [System.Globalization.CultureInfo]::GetCultureInfo($env:VOICE_LANG)) } catch {}
while (($line = [Console]::In.ReadLine()) -ne $null) {
    if ($line.Length -lt 3) { continue }
    if ($line.StartsWith('X|')) { $s.SpeakAsyncCancelAll() }
    [void]$s.SpeakAsync($line.Substring(2))
}
$s.SpeakAsyncCancelAll(); $s.Dispose()
"""

    def __init__(self, language: str = "en-US") -> None:
        self._process = None
        if sys.platform != "win32":
            log.info("Live voice cues need Windows Speech; disabled on %s", sys.platform)
            return
        try:
            env = dict(os.environ, VOICE_LANG=language)
            self._process = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", self._SCRIPT],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=env, text=True, encoding="ascii", errors="ignore",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            log.warning("Live voice cues disabled: %s", exc)

    @property
    def available(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def say(self, text: str, *, interrupt: bool = False) -> None:
        if not self.available:
            return
        try:
            self._process.stdin.write(("X|" if interrupt else "S|") + spoken_text(text) + "\n")
            self._process.stdin.flush()
        except (OSError, ValueError):
            self._process = None

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.stdin.close()
            process.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
