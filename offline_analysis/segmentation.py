"""Segment reviewed, UNMERGED upper-body phases; not a new phase predictor."""
from dataclasses import dataclass

import numpy as np

from offline_analysis.normalization import _timeline


PHASE_VOCAB = {
    'pushup': ('pu_plank', 'pu_descending', 'pu_bottom', 'pu_ascending'),
    'pullup': ('pu_hanging', 'pu_pulling', 'pu_top', 'pu_lowering'),
    'squat': ('sq_standing', 'sq_descending', 'sq_bottom', 'sq_ascending'),
}


@dataclass(frozen=True)
class Repetition:
    start: int
    turn: int
    return_start: int
    end: int
    segment: int

    def boundaries(self):
        return (self.start, self.turn, self.return_start, self.end)

    def durations(self, seconds, exercise):
        if exercise not in PHASE_VOCAB:
            raise ValueError('Only pushup, squat and pullup phase semantics are implemented')
        a, b, c, d = np.asarray(seconds)[list(self.boundaries())]
        departure, turn, returning = float(b-a), float(c-b), float(d-c)
        return dict(total_sec=float(d-a), departure_sec=departure, turn_interval_sec=turn,
                    return_sec=returning, eccentric_sec=departure if exercise != 'pullup' else returning,
                    concentric_sec=returning if exercise != 'pullup' else departure)


def canonical_phases(states, state_names, exercise):
    """Explicit vocabulary conversion; merged pu_up/pu_down cannot define boundaries."""
    if exercise not in PHASE_VOCAB:
        raise ValueError('Unsupported exercise')
    expected = PHASE_VOCAB[exercise]
    names = [str(n) for n in state_names]
    states = np.asarray(states)
    if len(names) != 4 or set(names) != set(expected):
        raise ValueError('Need four unmerged phases; merged live-model states are insufficient')
    if states.ndim != 1 or states.dtype.kind not in 'iu' or np.any((states < 0) | (states >= len(names))):
        raise ValueError('Invalid phase labels')
    return np.asarray([expected.index(names[int(s)]) for s in states], dtype=np.int64)


def segment_repetitions(seconds, phases, segments, *, min_rep_sec=.2, max_gap_sec=.15):
    """Accept rest -> departure -> turn -> return -> rest, with explicit abstentions.

    Each boundary is the FIRST source row of its phase. The last row is the
    first returned-rest sample, so tempo is measured on the original clock.
    Unknown phases (-1), discontinuities and cut edge cycles never count.
    """
    t, runs = _timeline(seconds, segments)
    p = np.asarray(phases)
    if p.shape != t.shape or p.dtype.kind not in 'iu' or np.any((p < -1) | (p > 3)):
        raise ValueError('Need canonical states -1,0,1,2,3 aligned with source time')
    if not np.isfinite([min_rep_sec, max_gap_sec]).all() or min_rep_sec <= 0 or max_gap_sec <= 0:
        raise ValueError('Invalid duration or gap limit')
    boundaries = np.r_[True, (runs[1:] != runs[:-1]) | (np.diff(t) > max_gap_sec)]
    chunks = np.split(np.arange(len(t)), np.flatnonzero(boundaries)[1:])
    complete, rejected = [], []
    for rows in chunks:
        candidate = []
        previous = -1
        for row in rows:
            state = int(p[row])
            if state == previous:
                continue
            if state == 1 and previous == 0:
                candidate = [int(row)]
            elif candidate and state == len(candidate) + 1 and len(candidate) < 3:
                candidate.append(int(row))
            elif candidate and len(candidate) == 3 and state == 0:
                rep = Repetition(*candidate, int(row), int(runs[row]))
                if t[row] - t[candidate[0]] >= min_rep_sec:
                    complete.append(rep)
                else:
                    rejected.append(dict(start_row=candidate[0], end_row=int(row), reason='duration_too_short'))
                candidate = []
            elif candidate:
                rejected.append(dict(start_row=candidate[0], end_row=int(row), reason='broken_phase_order_or_unknown'))
                candidate = []
            elif previous == -1 and state in (1, 2, 3):
                rejected.append(dict(start_row=int(row), end_row=None, reason='partial_start_without_rest'))
            previous = state
        if candidate:
            rejected.append(dict(start_row=candidate[0], end_row=int(rows[-1]), reason='partial_end_or_discontinuity'))
    return complete, rejected
