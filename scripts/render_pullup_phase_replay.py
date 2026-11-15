"""Render experimental phase predictions against their original CFR video."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.audit_exercise_collection import sha256


NAMES = ('HANGING', 'PULLING', 'TOP', 'LOWERING')
# title and phase names per exercise, in PHASE_VOCAB order
EXERCISES = {'pullup': ('PULL-UP', NAMES),
             'pushup': ('PUSH-UP', ('PLANK', 'DESCENDING', 'BOTTOM', 'ASCENDING')),
             'squat': ('SQUAT', ('STANDING', 'DESCENDING', 'BOTTOM', 'ASCENDING'))}
COLORS = ((230, 190, 60), (100, 200, 120), (80, 190, 245), (210, 140, 220))
EDGES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11),
         (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


NEUTRAL = (205, 205, 205)
# BGR. Codes 0/1/2 = within / outside / far outside the reference spread.
BAND_COLORS = ((90, 185, 80), (40, 185, 245), (60, 60, 230))
BAND_WORDS = ('WITHIN', 'OUTSIDE', 'FAR OUTSIDE')
# channel order of reference_band.JOINT_CHANNELS -> (joint, neighbour, neighbour)
BAND_JOINTS = {'left': ((7, 5, 9), (5, 7, 11), (11, 5, 13)),
               'right': ((8, 6, 10), (6, 8, 12), (12, 6, 14))}


def draw_joint_bands(canvas, kp, good, codes, side, joints=None):
    """Colour each assessed joint and the half of each adjoining bone nearest to it.

    joints: per channel, a list of (joint, neighbour, neighbour) triplets; by
    default one triplet per channel from BAND_JOINTS[side]. When several
    channels share a joint (depth and lockout both use the elbow) the WORST code
    wins, so a failing check is never painted over by a passing one.
    Half bones keep the picture unambiguous where two assessed joints share a
    bone (the upper arm). Unassessed (-1) or invisible joints are left neutral.
    """
    spec = joints if joints is not None else [[t] for t in BAND_JOINTS[side]]
    worst = {}
    for code, triplets in zip(codes, spec):
        for triplet in triplets:
            joint = int(triplet[0])
            if joint < 0 or code < 0:
                continue
            neighbours = tuple(int(n) for n in triplet[1:] if n >= 0)
            if int(code) > worst.get(joint, (-1, ()))[0]:
                worst[joint] = (int(code), neighbours)
    for joint, (code, neighbours) in worst.items():
        if not good[joint]:
            continue
        color, centre = BAND_COLORS[int(code)], kp[joint]
        for other in neighbours:
            if good[other]:
                middle = (centre + kp[other]) / 2
                cv2.line(canvas, tuple(centre.astype(int)), tuple(middle.astype(int)), color, 5, cv2.LINE_AA)
        cv2.circle(canvas, tuple(centre.astype(int)), 10, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(centre.astype(int)), 8, color, -1, cv2.LINE_AA)


def draw_band_legend(canvas, origin, diagnostic, words=BAND_WORDS, note=None):
    x, y = origin
    for color, word in zip(BAND_COLORS, words):
        if not word:
            continue
        cv2.circle(canvas, (x + 7, y - 5), 7, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, word, (x + 20, y), cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 230, 230), 1, cv2.LINE_AA)
        x += 34 + cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0][0]
    if note is None:
        note = ('the unreviewed clip\'s own spread | diagnostic, not a form rating' if diagnostic
                else 'the reference spread | not a form rating')
    cv2.putText(canvas, note, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .48, (190, 190, 190), 1, cv2.LINE_AA)


def active_sample(seconds, now, max_age):
    index = int(np.searchsorted(seconds, now + 1e-9, side='right') - 1)
    if index < 0 or now - seconds[index] > max_age + 1e-9:
        return None
    return index


def render(video, pose, predictions, output, *, cfr_fps, sessions=None, overlay=None, exercise='pullup'):
    video, pose, predictions, output = map(Path, (video, pose, predictions, output))
    if exercise not in EXERCISES:
        raise ValueError('Unsupported exercise for the replay')
    title, names = EXERCISES[exercise]
    bands = None
    if overlay is not None:
        with np.load(overlay, allow_pickle=False) as p:
            if str(p['version']) != 'joint_bands_v1' or str(p['side']) not in BAND_JOINTS:
                raise ValueError('Unsupported joint band overlay')
            bands = dict(seconds=p['seconds'], codes=p['codes'], side=str(p['side']),
                         diagnostic=bool(p['diagnostic']),
                         words=tuple(str(w) for w in p['legend_words']) if 'legend_words' in p.files else BAND_WORDS,
                         note=str(p['legend_note']) if 'legend_note' in p.files else None,
                         joints=p['channel_joints'].tolist() if 'channel_joints' in p.files else None)
        channels = len(bands['joints']) if bands['joints'] is not None else 3
        if (bands['codes'].shape != (len(bands['seconds']), channels) or np.any(np.diff(bands['seconds']) <= 0)
                or np.any((bands['codes'] < -1) | (bands['codes'] > 2))):
            raise ValueError('Malformed joint band overlay')
    preview, report_path = output.with_suffix('.jpg'), output.with_suffix('.json')
    if output.suffix.lower() != '.mp4' or any(p.exists() for p in (output, preview, report_path)):
        raise ValueError('Choose a new .mp4 output; existing artifacts are preserved')
    if not np.isfinite(cfr_fps) or cfr_fps <= 0:
        raise ValueError('Explicit positive CFR FPS required')
    provenance = json.loads(predictions.with_suffix('.json').read_text())
    if (provenance['input_sha256'] != sha256(pose)
            or provenance['clock'] != 'estimated_from_explicit_cfr_assumption'):
        raise ValueError('Predictions must match this pose file and the CFR clock')
    with np.load(predictions, allow_pickle=False) as p:
        times, states, raw = p['grid_seconds'], p['smoothed_states'], p['raw_states']
        ends = p['predicted_rep_seconds'][:, -1]
        source_ids = p['source_frame_ids']
    with np.load(pose, allow_pickle=False) as p:
        # Draw the two-pass smoothed skeleton when stored: it does not trail the body.
        points = p['rts_keypoints'] if 'rts_keypoints' in p.files else p['keypoints']
        scores, ids = p['scores'], p['frame_ids']
    session_states = None
    if sessions is not None:
        sessions = Path(sessions)
        session_report = json.loads(sessions.with_suffix('.json').read_text())
        if session_report['prediction_sha256'] != sha256(predictions):
            raise ValueError('Session report does not match predictions')
        with np.load(sessions, allow_pickle=False) as p:
            if not np.array_equal(p['grid_seconds'], times):
                raise ValueError('Session and phase clocks disagree')
            states = p['gated_states']
            ends = p['predicted_rep_seconds'][:, -1]
            session_states = p['session_states']
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError('Prediction clock must be strictly increasing')
    ages = times - source_ids / cfr_fps
    if np.any(ages < -1e-8) or np.any(ages > 1 / cfr_fps + 1e-6):
        raise ValueError('Prediction and source clocks disagree')
    lookup = {int(frame): i for i, frame in enumerate(ids)}
    cap = cv2.VideoCapture(str(video))
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or not np.isclose(fps, cfr_fps, rtol=1e-5) or n <= int(ids[-1]):
            raise ValueError('Video metadata is inconsistent with the CFR pose source')
        width = 960
        height = 2 * round((h * width / w) / 2)
        size = (width, height + 156)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        if not writer.isOpened():
            raise OSError('MP4 writer unavailable')
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = count / fps
            sample = active_sample(times, now, 1 / 15.)
            state = -1 if sample is None else int(states[sample])
            color = COLORS[state] if state >= 0 else (140, 140, 140)
            canvas = np.full((size[1], size[0], 3), 24, np.uint8)
            canvas[:height] = cv2.resize(frame, (width, height))
            row = lookup.get(count)
            if row is not None:
                kp = points[row] * np.array([width / w, height / h])
                good = (np.isfinite(kp).all(1) & (scores[row] >= .3)
                        & np.any(points[row] != 0, axis=1)
                        & (kp[:, 0] >= 0) & (kp[:, 0] < width)
                        & (kp[:, 1] >= 0) & (kp[:, 1] < height))
                # With joint bands the skeleton is neutral: phase colours would be
                # mistaken for the green/amber/red band colours.
                bone = color if bands is None else NEUTRAL
                for a, b in EDGES:
                    if good[a] and good[b]:
                        cv2.line(canvas, tuple(kp[a].astype(int)), tuple(kp[b].astype(int)), bone, 2, cv2.LINE_AA)
                for xy in kp[good]:
                    cv2.circle(canvas, tuple(xy.astype(int)), 4, bone, -1, cv2.LINE_AA)
                if bands is not None:
                    banded = active_sample(bands['seconds'], now, 1 / 15.)
                    if banded is not None:
                        draw_joint_bands(canvas, kp, good, bands['codes'][banded], bands['side'], bands['joints'])
            completed = int(np.searchsorted(ends, now + 1e-9, side='right'))
            phase = names[state] if state >= 0 else 'UNAVAILABLE'
            raw_state = -1 if sample is None else int(raw[sample])
            raw_name = names[raw_state] if raw_state >= 0 else 'UNAVAILABLE'
            detail = f'Raw phase: {raw_name}   Time: {now:.2f}s   Frame: {count}'
            if session_states is not None:
                session = 'UNAVAILABLE' if sample is None else str(session_states[sample]).upper()
                detail = f'Set: {session}   Time: {now:.2f}s   Frame: {count}'
            lines = (
                (f'{title} | {phase} | Completed cycles: {completed}', .72,
                 color if bands is None else (235, 235, 235)),
                (detail, .53, (230, 230, 230)),
                ('EXPERIMENTAL REPLAY | Phase colors are not form-quality ratings', .48, (190, 190, 190)),
                ('Stored poses / estimated CFR clock / silent replay', .48, (190, 190, 190)),
            )
            for line, (text, scale, ink) in enumerate(lines):
                if bands is not None and line == 2:
                    draw_band_legend(canvas, (20, height + 30 + 31 * line), bands['diagnostic'],
                                     bands['words'], bands['note'])
                    continue
                cv2.putText(canvas, text, (20, height + 30 + 31 * line),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 1, cv2.LINE_AA)
            writer.write(canvas)
            if count == n // 2 and not cv2.imwrite(str(preview), canvas):
                raise OSError('Preview write failed')
            count += 1
        if count != n:
            raise OSError(f'Incomplete decode: {count}/{n} frames')
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    report = dict(status='diagnostic_replay_not_independent_evaluation', frames=count,
                  fps=fps, dimensions=size, predicted_cycles=len(ends), audio=False,
                  video_sha256=sha256(video), pose_sha256=sha256(pose),
                  predictions_sha256=sha256(predictions), model_sha256=provenance['model_sha256'],
                  output_sha256=sha256(output))
    if sessions is not None:
        report['session_sha256'] = sha256(sessions)
        report['experimental_session_gate'] = True
    if overlay is not None:
        report['joint_band_overlay_sha256'] = sha256(Path(overlay))
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('video', 'pose', 'predictions', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--assume-cfr-fps', type=float, required=True)
    p.add_argument('--sessions', type=Path)
    a = p.parse_args()
    print(json.dumps(render(a.video, a.pose, a.predictions, a.output, cfr_fps=a.assume_cfr_fps, sessions=a.sessions), indent=2))


if __name__ == '__main__':
    main()
