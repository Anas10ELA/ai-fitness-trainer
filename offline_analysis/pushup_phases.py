"""Offline push-up phases from the elbow-angle curve; no learned model.

A recorded clip can be read in both directions, so a repetition is simply a
valley of the elbow angle between two tops. This needs no training data, which
matters here: the project has under 900 reviewed push-up frames, too few to
train and still hold some out. Those reviewed clips are used to EVALUATE this
segmenter instead (scripts/evaluate_pushup_phases.py).

States use segmentation.PHASE_VOCAB['pushup'] order:
    0 plank (arms extended) · 1 descending · 2 bottom · 3 ascending · -1 unknown
so segmentation.segment_repetitions() turns them into cycles exactly as for
pull-ups. Where the arm is not visible for longer than bridge_gap_sec the
samples stay -1 and break the cycle: a repetition is never assumed across a
real gap. A cycle cut by the start or end of the clip is not completed either.

Thresholds are fractions of each repetition's OWN amplitude, so shallow and deep
push-ups segment the same way. They describe the movement; they do not judge
depth or form.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import find_peaks

from offline_analysis.features import joint_angle
from offline_analysis.normalization import _timeline


ARMS = {'left': (5, 7, 9), 'right': (6, 8, 10)}


@dataclass(frozen=True)
class PushupPhasePolicy:
    min_pose_score: float = .3
    min_amplitude_deg: float = 25.       # smaller elbow excursions are not repetitions
    min_valley_gap_sec: float = .45      # two bottoms closer than this are one repetition
    smooth_sec: float = .2               # moving-median window on the angle
    top_fraction: float = .12            # within this share of the amplitude from the top = plank
    bottom_fraction: float = .15         # within this share from the valley = bottom
    edge_return_fraction: float = .75    # a cycle cut by the clip edge must recover this share
    bridge_gap_sec: float = .2           # label across a dropped pose frame or two, no further
    max_posture_change_deg: float = 25.  # knee / body-line change allowed between a cycle's two ends
    posture_window: int = 3              # samples averaged at each end
    # Anatomical limits of a leg reading. Below them the pose model has mis-placed a
    # leg joint (e.g. the ankle drawn on the shoulder line: body line 1-10 deg while the
    # athlete holds a plank), and the reading is treated as not visible.
    min_body_line_deg: float = 45.       # shoulder-hip-ankle: even a pike stays well above
    min_knee_deg: float = 20.            # hip-knee-ankle: full knee flexion is ~30 deg
    # Hands planted (2026-11-13): in a push-up the hands stay on the floor below the
    # shoulders and the BODY moves; waving or curling the arms while standing does the
    # opposite. Fixed from real push-ups only (Mendeley, labelled, Penn: wrists below the
    # shoulders in >= 71% of every rep's frames, wrist/shoulder vertical motion median 0.1).
    min_wrists_below_share: float = .5
    max_wrist_motion_ratio: float = 1.
    # Hands on the FLOOR (2026-11-14): below the hips, which a plank holds off the floor.
    # Live use counted a squat; on the 60 Mendeley squat clips 122 of 157 elbow cycles
    # passed the two rules above (arms moving with the body). Real push-ups: wrists below
    # the hips in >= 89% of a rep's frames (5th percentile, all views); squats: median 12%.
    # Set after seeing those squats; checked on Penn Action non-push-ups and push-ups.
    min_wrists_below_hips_share: float = .5
    # Legs still (2026-11-14): a squat bends the knees by tens of degrees within each rep;
    # a push-up (standard or on the knees) keeps the knee angle. After the hips rule, 35 of
    # the 157 squat cycles still passed (arms hanging, so wrists below the hips); knee range
    # within the rep: those squats p10 30 / median 49 deg, push-ups median 8 / p90 28 deg.
    # 40 deg removes 27 of the 35 and costs 15 of 355 push-up reps (4.2%, mostly leg glitches).
    max_knee_range_deg: float = 40.
    # Thigh near horizontal (2026-11-16): on all fours with the hips folded up (knees planted,
    # thigh near vertical) and bending the arms is not a push-up, standard or on the knees,
    # where the thigh stays in line with the torso. Side views only: a front view
    # foreshortens the thigh to ~80 deg. Side-view push-ups (Mendeley, 85 reps): thigh pitch
    # max 24 deg; the owner's kneeling reps: 36-65 deg. Set from those 8 reps.
    max_thigh_pitch_deg: float = 30.
    side_view_max_shoulder_ratio: float = .39     # same test as form_norms.FormPolicy


POLICY = PushupPhasePolicy()
VERSION = 'pushup_elbow_valley_v1'


def _smooth(angle, samples):
    """Moving median over finite neighbours; a missing sample stays missing."""
    if samples <= 1:
        return angle.copy()
    half, out = samples // 2, np.full_like(angle, np.nan)
    for i in np.flatnonzero(np.isfinite(angle)):
        window = angle[max(0, i-half):i+half+1]
        out[i] = np.median(window[np.isfinite(window)])
    return out


def _label_run(angle, t, policy):
    """One continuous, fully visible run of the elbow angle -> phase codes."""
    states = np.zeros(len(angle), dtype=np.int64)
    if len(angle) < 5:
        return states
    step = float(np.median(np.diff(t)))
    valleys, _ = find_peaks(-angle, prominence=policy.min_amplitude_deg,
                            distance=max(1, int(round(policy.min_valley_gap_sec / step))))
    for k, valley in enumerate(valleys):
        left = valleys[k-1] if k else 0
        right = valleys[k+1] if k + 1 < len(valleys) else len(angle) - 1
        top_before = left + int(np.argmax(angle[left:valley+1]))
        top_after = valley + int(np.argmax(angle[valley:right+1]))
        low = angle[valley]
        down, up = angle[top_before] - low, angle[top_after] - low
        if min(down, up) < policy.min_amplitude_deg:
            continue                                   # cut at an edge: not a full cycle
        # The clip may start or stop mid-repetition. If the edge side never gets
        # back near the other side's top, that side is unfinished: label it as
        # still moving so no rest state closes (or opens) the cycle.
        cut_end = top_after == len(angle) - 1 and up < policy.edge_return_fraction * down
        cut_start = top_before == 0 and down < policy.edge_return_fraction * up
        # Walk outward from the valley; thresholds are relative to this cycle.
        bottom_level = low + policy.bottom_fraction * min(down, up)
        a = valley
        while a > top_before and angle[a-1] <= bottom_level:
            a -= 1
        z = valley
        while z < top_after and angle[z+1] <= bottom_level:
            z += 1
        start = a
        while start > top_before and angle[start-1] < angle[top_before] - policy.top_fraction * down:
            start -= 1
        end = z
        while end < top_after and angle[end+1] < angle[top_after] - policy.top_fraction * up:
            end += 1
        if cut_start:
            start = 0
        if cut_end:
            end = len(angle) - 1
        states[start:a] = 1
        states[a:z+1] = 2
        states[z+1:end+1] = 3
    # A clip that begins at the bottom or ends on the way down has no valley
    # with a top on both sides. Those samples are movement, not plank.
    first = valleys[0] if len(valleys) else len(angle) - 1
    lead_top = int(np.argmax(angle[:first+1]))
    lead = angle[lead_top] - np.min(angle[:lead_top+1])
    if lead >= policy.min_amplitude_deg:
        states[:lead_top+1][angle[:lead_top+1] < angle[lead_top] - policy.top_fraction * lead] = 3
    last = valleys[-1] if len(valleys) else 0
    tail_top = last + int(np.argmax(angle[last:]))
    tail = angle[tail_top] - np.min(angle[tail_top:])
    if tail >= policy.min_amplitude_deg:
        states[tail_top:][angle[tail_top:] < angle[tail_top] - policy.top_fraction * tail] = 1
    return states


def pushup_phases(keypoints, scores, seconds, segments, *, side=None, policy=POLICY):
    """Return dict(states, side, elbow_deg, policy). states: (T,) in {-1, 0, 1, 2, 3}.

    side: 'left' / 'right', or None to use the arm visible in more samples.
    One arm is used for the whole clip; it is never switched frame by frame.
    """
    t, runs = _timeline(seconds, segments)
    points, c = np.asarray(keypoints, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    if points.shape != (len(t), 17, 2) or c.shape != (len(t), 17):
        raise ValueError('Expected COCO-17 pixels (T,17,2) and scores (T,17)')
    if side not in (None, 'left', 'right'):
        raise ValueError('side must be left, right or None')
    valid = (np.isfinite(points).all(axis=2) & np.any(points != 0, axis=2) & np.isfinite(c)
             & (c >= policy.min_pose_score))
    confidence = np.where(valid, 1., 0.)
    angles = {name: joint_angle(points, confidence, triplet)[0] for name, triplet in ARMS.items()}
    if side is None:
        side = max(ARMS, key=lambda name: int(np.isfinite(angles[name]).sum()))
    states, smoothed, bridged = label_signal(angles[side], t, runs, policy)
    return dict(states=states, side=side, elbow_deg=smoothed, bridged=bridged,
                policy=asdict(policy), version=VERSION)


def label_signal(raw, t, runs, policy=POLICY):
    """Phase states from any 1-D signal whose repetitions are valleys between tops.

    Units only enter through policy.min_amplitude_deg (the smallest valley that
    counts); the other thresholds are fractions of each repetition's amplitude.
    Returns (states, smoothed_signal, bridged_mask).
    """
    raw = np.asarray(raw, dtype=np.float64)
    states = np.full(len(t), -1, dtype=np.int64)
    smoothed = np.full(len(t), np.nan)
    bridged = np.zeros(len(t), dtype=bool)
    for run in np.unique(runs):
        rows = np.flatnonzero(runs == run)
        seen = rows[np.isfinite(raw[rows])]
        if not len(seen):
            continue
        # One or two dropped pose frames must not void a repetition, so the
        # PHASE LABEL is carried across gaps up to bridge_gap_sec (the angle
        # there is linearly interpolated for labelling only and flagged in
        # bridged). Longer gaps split the run. Measurements never use this.
        cuts = np.flatnonzero(np.diff(t[seen]) > policy.bridge_gap_sec + 1e-9) + 1
        for part in np.split(seen, cuts):
            block = np.arange(part[0], part[-1] + 1)
            missing = ~np.isfinite(raw[block])
            angle = np.interp(t[block], t[part], raw[part])
            step = float(np.median(np.diff(t[block]))) if len(block) > 1 else 1.
            window = max(1, int(round(policy.smooth_sec / step)) | 1)
            angle = _smooth(angle, window)
            smoothed[block] = np.where(missing, np.nan, angle)
            bridged[block] = missing
            states[block] = _label_run(angle, t[block], policy)
    return states, smoothed, bridged


LEGS = {'left': (5, 11, 13, 15), 'right': (6, 12, 14, 16)}


def hands_planted_gate(keypoints, scores, repetitions, side, *, policy=POLICY):
    """Reject elbow cycles where the hands are not planted below the shoulders.

    Per rep, on frames where the counted arm's shoulder and wrist are visible: the wrist
    must be below the shoulder (image y larger) in at least min_wrists_below_share of
    them, below the hip in at least min_wrists_below_hips_share of the frames where the
    hip is visible too (hands on the floor; squats fail this), and the wrist's vertical
    range (P90-P10) must not exceed max_wrist_motion_ratio times the shoulder's. The knee
    angle (hip-knee-ankle) must not change by more than max_knee_range_deg within the rep
    (a squat bends the knees; a push-up does not). In a side view the thigh (hip to knee) must
    stay within max_thigh_pitch_deg of horizontal: on all fours with the hips folded up the
    thigh is near vertical. Hidden hips or legs: those rules are skipped. Fewer than 3 such frames: kept, unverified. View-independent:
    it holds side-on and facing the camera, where a torso-tilt rule fails.
    Returns (kept, rejected).
    """
    points, c = np.asarray(keypoints, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    s, w, h = {'left': (5, 9, 11), 'right': (6, 10, 12)}[side]
    # A joint at (0, 0) is missing (the live filter zeroes joints it has lost): treat it as
    # unseen, as pushup_phases does. Live replay of clip 006: zeroed knees made 7 of 15 real
    # push-ups look like 55-148 deg knee bends.
    seen = np.isfinite(points).all(axis=2) & np.any(points != 0, axis=2) & (c >= policy.min_pose_score)
    kept, rejected = [], []
    for rep in repetitions:
        rows = np.arange(rep.start, rep.end + 1)
        ok = seen[rows, s] & seen[rows, w]
        if ok.sum() < 3:
            kept.append(rep)
            continue
        sy, wy = points[rows[ok], s, 1], points[rows[ok], w, 1]
        below = float(np.mean(wy > sy))
        s_range = float(np.percentile(sy, 90) - np.percentile(sy, 10))
        w_range = float(np.percentile(wy, 90) - np.percentile(wy, 10))
        ratio = w_range / max(s_range, 1e-6)
        hip_ok = ok & seen[rows, h]
        below_hips = (float(np.mean(points[rows[hip_ok], w, 1] > points[rows[hip_ok], h, 1]))
                      if hip_ok.sum() >= 3 else None)          # hips hidden: this rule is not applied
        knee_ok = seen[rows][:, [h, h + 2, h + 4]].all(axis=1)
        knee_range = None
        if knee_ok.sum() >= 3:
            knee = joint_angle(points[rows[knee_ok]], np.ones((knee_ok.sum(), points.shape[1])), (h, h + 2, h + 4))[0]
            knee = knee[np.isfinite(knee)]
            if len(knee) >= 3:
                knee_range = float(np.percentile(knee, 90) - np.percentile(knee, 10))
        # Camera view of this rep (shoulder width / torso length) and thigh pitch from horizontal.
        view_ok = seen[rows][:, [5, 6, 11, 12]].all(axis=1)
        view_ratio = thigh_pitch = None
        if view_ok.sum() >= 3:
            v = points[rows[view_ok]]
            width = np.linalg.norm(v[:, 5] - v[:, 6], axis=1)
            torso = np.linalg.norm(v[:, [5, 6]].mean(axis=1) - v[:, [11, 12]].mean(axis=1), axis=1)
            good = torso > 1e-6
            view_ratio = float(np.median(width[good] / torso[good])) if good.sum() >= 3 else None
        thigh_ok = seen[rows][:, [h, h + 2]].all(axis=1)
        if thigh_ok.sum() >= 3:
            d = points[rows[thigh_ok], h + 2] - points[rows[thigh_ok], h]
            thigh_pitch = float(np.median(np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))))
        if (view_ratio is not None and view_ratio <= policy.side_view_max_shoulder_ratio
                and thigh_pitch is not None and thigh_pitch > policy.max_thigh_pitch_deg):
            rejected.append(dict(start_row=rep.start, end_row=rep.end, reason='kneeling_with_hips_folded',
                                 thigh_pitch_deg=round(thigh_pitch, 1), shoulder_ratio=round(view_ratio, 2)))
        elif knee_range is not None and knee_range > policy.max_knee_range_deg:
            rejected.append(dict(start_row=rep.start, end_row=rep.end, reason='knees_bending_like_a_squat',
                                 knee_range_deg=round(knee_range, 1)))
        elif (below < policy.min_wrists_below_share or ratio > policy.max_wrist_motion_ratio
                or (below_hips is not None and below_hips < policy.min_wrists_below_hips_share)):
            rejected.append(dict(start_row=rep.start, end_row=rep.end, reason='hands_not_planted',
                                 wrists_below_share=round(below, 2), wrist_motion_ratio=round(ratio, 2),
                                 wrists_below_hips_share=None if below_hips is None else round(below_hips, 2)))
        else:
            kept.append(rep)
    return kept, rejected


def posture_gate(keypoints, scores, repetitions, side, *, policy=POLICY):
    """Reject elbow cycles that are not push-ups because the body changed posture.

    Dropping to the knees or standing up bends the elbows too. A push-up, standard
    or knee-supported, starts and ends in the SAME posture, so the knee angle
    (hip-knee-ankle) and the body line (shoulder-hip-ankle) at the two ends of a
    cycle must agree within max_posture_change_deg. Mid-cycle values are ignored
    on purpose: a single mis-tracked frame must not void a repetition. Frames whose
    leg reading is anatomically impossible (min_body_line_deg / min_knee_deg) are
    dropped from both measures before the ends are compared.

    Returns (kept, rejected, checks). When the legs are not visible the cycle is
    kept and its check says 'unverified': missing evidence is reported, not
    turned into a rejection.
    """
    points, c = np.asarray(keypoints, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    valid = (np.isfinite(points).all(axis=2) & np.any(points != 0, axis=2) & np.isfinite(c)
             & (c >= policy.min_pose_score))
    confidence = np.where(valid, 1., 0.)
    shoulder, hip, knee, ankle = LEGS[side]
    measures = dict(knee=joint_angle(points, confidence, (hip, knee, ankle))[0],
                    body_line=joint_angle(points, confidence, (shoulder, hip, ankle))[0])
    impossible = (measures['body_line'] < policy.min_body_line_deg) | (measures['knee'] < policy.min_knee_deg)
    measures = {name: np.where(impossible, np.nan, angle) for name, angle in measures.items()}
    kept, rejected, checks = [], [], []
    for rep in repetitions:
        change = {}
        for name, angle in measures.items():
            before = angle[max(0, rep.start - policy.posture_window + 1):rep.start + 1]
            after = angle[rep.end:rep.end + policy.posture_window]
            if np.isfinite(before).any() and np.isfinite(after).any():
                change[name] = float(abs(np.nanmedian(after) - np.nanmedian(before)))
        if not change:
            kept.append(rep); checks.append(dict(status='unverified', reason='legs_not_visible'))
        elif max(change.values()) > policy.max_posture_change_deg:
            rejected.append(dict(start_row=rep.start, end_row=rep.end, reason='posture_changed_not_a_pushup',
                                 change_deg=change))
        else:
            kept.append(rep); checks.append(dict(status='same_posture', change_deg=change))
    return kept, rejected, checks
