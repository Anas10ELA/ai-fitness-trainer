"""Does the push-up tracking check refuse the clips our pose model really tracks badly?

Data: Penn Action (Zhang, Zhu, Derpanis, ICCV 2013; https://dreamdragon.github.io/PennAction),
pushup sequences only (211). Hand-annotated 13 joints per frame with visibility. No licence is
stated (citation requested) and the footage comes from YouTube: INTERNAL ACADEMIC EVALUATION
ONLY, nothing here is redistributed (see data/external/penn_action/SOURCES.md).

Protocol, fixed before any result was seen (2026-11-13):
  * each sequence goes through the upload pipeline: frames -> H.264 -> normalize (15 fps,
    960 px) -> YOLO + RTMPose -> RTS; annotations are taken at the same source frames;
  * the counting arm is the one pushup_phases picks; its elbow angle from OUR keypoints is
    compared with the elbow angle from the ANNOTATED joints of the same arm, on frames where
    the annotation marks shoulder, elbow and wrist visible (left/right taken as annotated,
    with the mapping that fits better chosen once per clip, because label conventions vary);
  * a clip is BADLY TRACKED when >= 10% of those frames are off by more than 30 deg;
  * reported: tracking_quality status vs badly tracked (refused / passed), and the push-up
    count from our keypoints vs the count from the annotated joints (same segmenter).
  * ADDED after seeing the clip LENGTHS (not any result): most clips are one rep of 15-19
    frames at 15 fps, below the upload rule's 20 steps, so the LIVE per-rep rule is also
    reported: a rep is refused when any step is impossible on the smoothed OR raw keypoints.

    python -m scripts.evaluate_penn_tracking prepare      # frames -> pose.npz per sequence
    python -m scripts.evaluate_penn_tracking evaluate [--output results/penn_action/tracking_evaluation.json]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/external/penn_action/Penn_Action'
OUT = ROOT/'results/penn_action'
TARGET = 'largest'                      # person lock (--target)
POSE = 'fixed'                          # 'fixed' (POSEFIX-3, the box is honoured) or 'pre_fix' (old run, kept as baseline)


def pose_dir(seq):
    if POSE == 'pre_fix':
        return OUT/seq if TARGET == 'largest' else ROOT/'results'/f'penn_action_{TARGET}'/seq
    return ROOT/'results'/f'penn_action_posefix3_{TARGET}'/seq
SOURCE_FPS = 30.          # Penn Action does not state a frame rate; YouTube footage, assumed 30
BAD_ANGLE_DEG = 30.
BAD_FRAME_SHARE = .10
# Penn Action joint order -> COCO-17 index
PENN_TO_COCO = {1: 5, 2: 6, 3: 7, 4: 8, 5: 9, 6: 10, 7: 11, 8: 12, 9: 13, 10: 14, 11: 15, 12: 16}


def sequences():
    from scipy.io import loadmat
    for path in sorted((DATA/'labels').glob('*.mat')):
        label = loadmat(path)
        if str(np.squeeze(label['action'])) != 'pushup':
            continue
        yield path.stem, label


def prepare():
    from offline_analysis.smoothing import add_rts_to_pose
    from scripts.extract_keypoints import KeypointExtractor
    from scripts.review_uploaded_video import normalize
    extractor = KeypointExtractor(skip=1, detector='rtmdet' if TARGET == 'rtmdet_refined' else 'yolo')
    if TARGET == 'refined_nopad':                # no extra POSEFIX-1 padding (the model pads 1.25x itself)
        extractor.pose._PAD_RATIO_X = extractor.pose._PAD_RATIO_TOP = extractor.pose._PAD_RATIO_BOTTOM = 0.
    for seq, label in sequences():
        folder = OUT/seq
        if POSE == 'fixed' or TARGET != 'largest':   # same normalized video, new pose call / person lock
            target_dir = pose_dir(seq)
            if (target_dir/'pose.npz').exists() or not (folder/'normalized.mp4').exists():
                continue
            target_dir.mkdir(parents=True, exist_ok=True)
            video = str(folder/'normalized.mp4')
            pose = (extractor.extract(video, follow_person=True) if TARGET == 'follow'
                    else extractor.extract(video, refine=True) if TARGET in ('refined', 'refined_nopad', 'rtmdet_refined')
                    else extractor.extract(video, target=TARGET))
            if pose is None:
                (target_dir/'no_pose').write_text('no person found')
                continue
            pose = add_rts_to_pose(pose, cfr_fps=15)
            np.savez_compressed(target_dir/'pose.partial.npz', **pose)
            (target_dir/'pose.partial.npz').rename(target_dir/'pose.npz')
            print('done', seq, flush=True)
            continue
        if (folder/'pose.npz').exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        source = folder/'source.mp4'
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-framerate', str(SOURCE_FPS),
                        '-i', str(DATA/'frames'/seq/'%06d.jpg'), '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264', '-preset', 'fast',
                        '-crf', '17', '-pix_fmt', 'yuv420p', str(source)], capture_output=True)
        if not source.exists() or source.stat().st_size == 0:
            (folder/'no_pose').write_text('frames could not be encoded')
            print('NO VIDEO', seq, flush=True)
            continue
        normalized = folder/'normalized.mp4'
        try:
            normalize(source, normalized, 'auto')
        except ValueError as error:                  # e.g. under 1 s: the upload refuses it too
            source.unlink()
            (folder/'no_pose').write_text(f'refused by the upload pipeline: {error}')
            print('REFUSED', seq, error, flush=True)
            continue
        source.unlink()
        pose = extractor.extract(str(normalized))
        if pose is None:
            (folder/'no_pose').write_text('no person found')
            print('NO POSE', seq, flush=True)
            continue
        pose = add_rts_to_pose(pose, cfr_fps=15)
        tmp = folder/'pose.partial.npz'
        np.savez_compressed(tmp, **pose)
        tmp.rename(folder/'pose.npz')
        print('done', seq, len(pose['frame_ids']), 'frames', flush=True)


def annotated_coco(label, rows, scale):
    """Annotated joints at the given SOURCE frame rows, as COCO-17 pixels in the normalized video."""
    x, y, vis = np.asarray(label['x'], float), np.asarray(label['y'], float), np.asarray(label['visibility'], bool)
    kp = np.full((len(rows), 17, 2), np.nan)
    seen = np.zeros((len(rows), 17), dtype=bool)
    for penn, coco in PENN_TO_COCO.items():
        kp[:, coco, 0], kp[:, coco, 1] = x[rows, penn] * scale, y[rows, penn] * scale
        seen[:, coco] = vis[rows, penn]
    return kp, seen


def evaluate_sequence(seq, label):
    import cv2
    from offline_analysis.features import joint_angle
    from offline_analysis.pushup_phases import posture_gate, pushup_phases
    from offline_analysis.segmentation import segment_repetitions
    from offline_analysis.smoothing import measurement_keypoints
    from offline_analysis.tracking_quality import tracking_quality
    from scripts.prepare_offline_pose import load_pose_input
    folder = OUT/seq
    if not (pose_dir(seq)/'pose.npz').exists():
        reason = next((p.read_text() for p in (pose_dir(seq)/'no_pose', folder/'no_pose') if p.exists()), 'not prepared')
        return dict(sequence=seq, status='refused_short' if 'refused' in reason else 'no_pose', reason=reason,
                    view=str(np.squeeze(label['pose'])))
    _, scores, seconds, segments, ids, _ = load_pose_input(pose_dir(seq)/'pose.npz', cfr_fps=15.)
    with np.load(pose_dir(seq)/'pose.npz', allow_pickle=False) as saved:
        kp = measurement_keypoints(saved)
        raw = saved['keypoints'].astype(np.float64)
    segments = np.cumsum(np.r_[True, (np.diff(segments) != 0) | (np.diff(ids) != 1)]) - 1
    scores = np.where(np.isfinite(scores), np.clip(scores, 0, 1), 0.)
    cap = cv2.VideoCapture(str(folder/'normalized.mp4'))
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()
    original = cv2.imread(str(DATA/'frames'/seq/'000001.jpg'))
    scale = width / original.shape[1]
    nframes = int(np.squeeze(label['nframes']))
    rows = np.clip(np.round(ids * SOURCE_FPS / 15.).astype(int), 0, nframes - 1)   # normalized frame -> source frame
    truth, seen = annotated_coco(label, rows, scale)
    # Is the tracked person the annotated athlete? Torso centre inside the annotated box.
    centre = np.nanmean(kp[:, [5, 6, 11, 12]], axis=1)
    box = np.asarray(label['bbox'], float)[rows] * scale
    ok = np.isfinite(centre).all(axis=1)
    inside = (centre[:, 0] >= box[:, 0]) & (centre[:, 0] <= box[:, 2]) & (centre[:, 1] >= box[:, 1]) & (centre[:, 1] <= box[:, 3])
    athlete_share = float(inside[ok].mean()) if ok.any() else None

    phases = pushup_phases(kp, scores, seconds, segments)
    side = phases['side']
    arms = {'left': (5, 7, 9), 'right': (6, 8, 10)}
    ours = joint_angle(kp, (scores >= .3).astype(float), arms[side])[0]
    best = None
    for name, tri in arms.items():                       # annotated arm that matches ours better
        true = joint_angle(truth, seen.astype(float), tri)[0]          # NaN where a joint is not visible
        both = np.isfinite(ours) & np.isfinite(true)
        if both.sum() >= 10:
            err = np.abs(ours[both] - true[both])
            if best is None or np.median(err) < best[1]:
                best = (name, float(np.median(err)), float((err > BAD_ANGLE_DEG).mean()), int(both.sum()))
    quality = tracking_quality(kp, scores, seconds, side)
    from dataclasses import replace
    from offline_analysis.tracking_quality import POLICY as TRACKING
    per_rep = replace(TRACKING, min_steps=1)
    live = [tracking_quality(points, scores, seconds, side, policy=per_rep) for points in (kp, raw)]
    live_status = 'unreliable' if any(q['status'] == 'unreliable' for q in live) else live[0]['status']

    def count(points, conf):
        result = pushup_phases(points, conf, seconds, segments, side=side)
        reps, _ = segment_repetitions(seconds, result['states'], segments)
        reps, _, _ = posture_gate(points, conf, reps, side)
        from offline_analysis.pushup_phases import hands_planted_gate
        reps, _ = hands_planted_gate(points, conf, reps, side)
        return len(reps)
    truth_conf = np.where(seen, 1., 0.)
    truth_filled = np.where(seen[..., None], truth, 0.)
    row = dict(sequence=seq, frames=len(ids), view=str(np.squeeze(label['pose'])), arm=side,
               athlete_share=athlete_share, wrong_person=athlete_share is not None and athlete_share < .5,
               tracking=quality['status'], tracking_share=quality.get('bad_step_share'), tracking_live=live_status,
               reps_ours=count(kp, scores), reps_annotated=count(truth_filled, truth_conf))
    if best is None:
        return dict(row, status='arm_not_comparable')
    return dict(row, status='compared', annotated_arm=best[0], median_elbow_error_deg=best[1],
                share_frames_off=best[2], compared_frames=best[3], badly_tracked=best[2] >= BAD_FRAME_SHARE)


def live_summary(rows):
    """Per-rep (live) rule on every compared clip, overall and side views only."""
    out = {}
    for name, keep in (('all_views', lambda r: True), ('side_views', lambda r: r['view'] in ('left', 'right'))):
        done = [r for r in rows if r['status'] == 'compared' and keep(r) and r['tracking_live'] != 'not_enough_data']
        bad = [r for r in done if r['badly_tracked']]
        good = [r for r in done if not r['badly_tracked']]
        out[name] = dict(compared=len(done), badly_tracked=len(bad), well_tracked=len(good),
                         bad_refused=sum(r['tracking_live'] == 'unreliable' for r in bad),
                         good_refused=sum(r['tracking_live'] == 'unreliable' for r in good))
    return out


def evaluate(output):
    rows = [evaluate_sequence(seq, label) for seq, label in sequences()]
    for r in rows:
        print(json.dumps(r), flush=True)
    done = [r for r in rows if r['status'] == 'compared' and r['tracking'] != 'not_enough_data']
    bad = [r for r in done if r['badly_tracked']]
    good = [r for r in done if not r['badly_tracked']]

    def counts(group):
        errors = [abs(r['reps_ours'] - r['reps_annotated']) for r in group]
        return dict(clips=len(group), exact=sum(e == 0 for e in errors), within_one=sum(e <= 1 for e in errors),
                    mean_abs_error=float(np.mean(errors)) if errors else None)
    refused = [r for r in done if r['tracking'] == 'unreliable']
    kept = [r for r in done if r['tracking'] == 'ok']
    summary = dict(
        protocol=__doc__.split('Protocol')[1].split('python -m')[0].strip(),
        sequences=len(rows), compared=len(done), not_compared=len(rows) - len(done),
        badly_tracked=len(bad), well_tracked=len(good),
        bad_refused=sum(r['tracking'] == 'unreliable' for r in bad),
        good_refused=sum(r['tracking'] == 'unreliable' for r in good),
        count_error_refused=counts(refused), count_error_kept=counts(kept),
        count_error_badly_tracked=counts(bad), count_error_well_tracked=counts(good),
        live_rule=live_summary(rows), person_lock=TARGET, pose_call=POSE,
        wrong_person=dict(all_views=sum(bool(r.get('wrong_person')) for r in rows),
                          side_views=sum(bool(r.get('wrong_person')) for r in rows if r.get('view') in ('left', 'right')),
                          tracked=sum(r.get('athlete_share') is not None for r in rows)),
        caveats=['Penn Action frame rate is not stated; 30 fps assumed (affects speeds and timing)',
                 'Clips are short (mostly a few seconds), so 1% of steps is often a single jump',
                 'Annotated joints are a reference, not perfect; left/right mapping chosen per clip',
                 'Counts are compared with the count from annotated joints by the same segmenter, not with hand-counted reps',
                 'Internal academic evaluation; footage originates from YouTube and is not redistributed'])
    print(json.dumps(summary, indent=2))
    if output:
        output = Path(output)
        if output.exists():
            raise SystemExit('Choose a new output path; previous results are not overwritten')
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dict(summary=summary, sequences=rows), indent=2, allow_nan=False), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=('prepare', 'evaluate'))
    p.add_argument('--output')
    p.add_argument('--target', default='largest', choices=('largest', 'horizontal', 'follow', 'refined', 'refined_nopad', 'rtmdet_refined'))
    p.add_argument('--pose', default='fixed', choices=('fixed', 'pre_fix'))
    args = p.parse_args()
    global TARGET, POSE
    TARGET, POSE = args.target, args.pose
    prepare() if args.step == 'prepare' else evaluate(args.output)


if __name__ == '__main__':
    main()
