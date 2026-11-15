"""Does the push-up counter count movements that are not push-ups? (the "hands planted" gate)

Negatives: 20 sequences per non-push-up Penn Action class (internal academic evaluation,
see data/external/penn_action/SOURCES.md), run through the upload pipeline (refine lock,
RTS) and the push-up segmenter + posture gate, with and without the hands-planted gate.
Positives: the Mendeley push-up clips, the labelled clips and the Penn push-up clips.

Gate fixed from POSITIVES only, before any negative was measured (2026-11-13): a rep counts
when the wrists are below the shoulders in at least half of its frames and the wrists move
vertically no more than the shoulders (hands planted, body moving).

    python -m scripts.evaluate_pushup_gate prepare
    python -m scripts.evaluate_pushup_gate evaluate [--output results/penn_action/pushup_gate_evaluation.json]
"""
import argparse
import json
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'data/external/penn_action/Penn_Action.tar.gz'
DATA = ROOT/'data/external/penn_action/Penn_Action'
OUT = ROOT/'results/penn_action_negatives'
CLASSES = ('baseball_pitch', 'baseball_swing', 'bench_press', 'bowl', 'clean_and_jerk', 'golf_swing',
           'jump_rope', 'jumping_jacks', 'pullup', 'situp', 'squat', 'strum_guitar', 'tennis_forehand',
           'tennis_serve')
PER_CLASS = 20


def extract_archive():
    """Labels of all sequences (small), then frames of the first PER_CLASS of each negative class."""
    from scipy.io import loadmat
    with tarfile.open(ARCHIVE, 'r:gz') as tar:
        for m in tar:
            p = PurePosixPath(m.name)
            if p.is_absolute() or '..' in p.parts:
                raise SystemExit('unsafe member in archive')
            if m.isfile() and 'labels' in p.parts and not (DATA/'labels'/p.name).exists():
                tar.extract(m, ROOT/'data/external/penn_action')
    chosen = {}
    for path in sorted((DATA/'labels').glob('*.mat')):
        action = str(np.squeeze(loadmat(path)['action']))
        if action in CLASSES and len(chosen.setdefault(action, [])) < PER_CLASS:
            chosen[action].append(path.stem)
    wanted = {s for seqs in chosen.values() for s in seqs}
    with tarfile.open(ARCHIVE, 'r:gz') as tar:
        for m in tar:
            parts = PurePosixPath(m.name).parts
            if m.isfile() and 'frames' in parts and parts[parts.index('frames') + 1] in wanted:
                if not (ROOT/'data/external/penn_action'/m.name).exists():
                    tar.extract(m, ROOT/'data/external/penn_action')
    return chosen


def prepare():
    import imageio_ffmpeg
    from offline_analysis.smoothing import add_rts_to_pose
    from scripts.extract_keypoints import KeypointExtractor
    from scripts.review_uploaded_video import normalize
    chosen = extract_archive()
    (OUT/'chosen.json').parent.mkdir(parents=True, exist_ok=True)
    (OUT/'chosen.json').write_text(json.dumps(chosen, indent=1))
    extractor = KeypointExtractor(skip=1)
    for action, seqs in chosen.items():
        for seq in seqs:
            folder = OUT/seq
            if (folder/'pose.npz').exists() or (folder/'no_pose').exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            source = folder/'source.mp4'
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-framerate', '30',
                            '-i', str(DATA/'frames'/seq/'%06d.jpg'), '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
                            '-c:v', 'libx264', '-preset', 'fast', '-crf', '17', '-pix_fmt', 'yuv420p', str(source)],
                           capture_output=True)
            try:
                normalize(source, folder/'normalized.mp4', 'auto')
            except ValueError as error:
                (folder/'no_pose').write_text(f'refused by the upload pipeline: {error}')
                continue
            finally:
                source.unlink(missing_ok=True)
            pose = extractor.extract(str(folder/'normalized.mp4'), refine=True)
            if pose is None:
                (folder/'no_pose').write_text('no person found')
                continue
            pose = add_rts_to_pose(pose, cfr_fps=15)
            np.savez_compressed(folder/'pose.partial.npz', **pose)
            (folder/'pose.partial.npz').rename(folder/'pose.npz')
            print('done', action, seq, flush=True)


def counts(pose_path=None, arrays=None):
    """(reps without the hands gate, reps with it) for one clip."""
    from offline_analysis.pushup_phases import hands_planted_gate, posture_gate, pushup_phases
    from offline_analysis.segmentation import segment_repetitions
    if arrays is None:
        from offline_analysis.smoothing import measurement_keypoints
        from scripts.prepare_offline_pose import load_pose_input
        _, sc, sec, seg, ids, _ = load_pose_input(pose_path, cfr_fps=15.)
        with np.load(pose_path, allow_pickle=False) as z:
            kp = measurement_keypoints(z)
        seg = np.cumsum(np.r_[True, (np.diff(seg) != 0) | (np.diff(ids) != 1)]) - 1
        sc = np.where(np.isfinite(sc), np.clip(sc, 0, 1), 0.)
    else:
        kp, sc, sec, seg = arrays
    st = pushup_phases(kp, sc, sec, seg)
    reps, _ = segment_repetitions(sec, st['states'], seg)
    reps, _, _ = posture_gate(kp, sc, reps, st['side'])
    kept, _ = hands_planted_gate(kp, sc, reps, st['side'])
    return len(reps), len(kept)


def evaluate(output):
    chosen = json.loads((OUT/'chosen.json').read_text())
    neg = {}
    for action, seqs in chosen.items():
        rows = [counts(OUT/s/'pose.npz') for s in seqs if (OUT/s/'pose.npz').exists()]
        neg[action] = dict(clips=len(rows), clips_with_reps_before=sum(a > 0 for a, _ in rows),
                           reps_before=sum(a for a, _ in rows), clips_with_reps_after=sum(b > 0 for _, b in rows),
                           reps_after=sum(b for _, b in rows))
    pos = {}
    groups = {'mendeley': sorted((ROOT/'results/form_dataset/pushup').glob('mv_*/pose.npz')),
              'penn_pushups': sorted((ROOT/'results/penn_action_posefix3_refined_nopad').glob('*/pose.npz'))}
    for name, paths in groups.items():
        rows = [counts(p) for p in paths]
        pos[name] = dict(clips=len(rows), reps_before=sum(a for a, _ in rows), reps_after=sum(b for _, b in rows))
    rows = []
    for p in sorted((ROOT/'results/upper_body_review').glob('*_labels/pushup/*.npz')):
        with np.load(p) as z:
            kp, sc, ids = z['keypoints'].astype(float), np.clip(z['scores'], 0, 1), z['frame_ids']
            ref = len(z['rep_starts'])
        a, b = counts(arrays=(kp, sc, (ids - ids[0]) / 15., np.zeros(len(ids), int)))
        rows.append((a, b, ref))
    pos['labelled'] = dict(clips=len(rows), reference_reps=sum(r for *_, r in rows),
                           reps_before=sum(a for a, *_ in rows), reps_after=sum(b for _, b, _ in rows))
    report = dict(protocol=__doc__.split('Gate fixed')[1].split('python -m')[0].strip(),
                  negatives=neg, positives=pos,
                  negatives_total=dict(clips=sum(v['clips'] for v in neg.values()),
                                       reps_before=sum(v['reps_before'] for v in neg.values()),
                                       reps_after=sum(v['reps_after'] for v in neg.values())),
                  caveats=['Penn Action clips are short (about 1-3 s), so counts per clip are small',
                           'Negatives are other sports and exercises, not people waving at a webcam',
                           'Internal academic evaluation; footage originates from YouTube'])
    print(json.dumps(report, indent=1))
    if output:
        output = Path(output)
        if output.exists():
            raise SystemExit('Choose a new output path; previous results are not overwritten')
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=('prepare', 'evaluate'))
    p.add_argument('--output')
    args = p.parse_args()
    prepare() if args.step == 'prepare' else evaluate(args.output)


if __name__ == '__main__':
    main()
