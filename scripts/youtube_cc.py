"""Collect external form clips (YouTube CC BY, or own recordings) for evaluation.

Workflow; nothing is downloaded from YouTube and nothing counts until reviewed:

  1. add      register candidate URLs with exercise and camera view
                python -m scripts.youtube_cc add --exercise squat --view side URL [URL ...]
  2. verify   licence via the official YouTube Data API (metadata only).
              Needs a key in the YOUTUBE_API_KEY environment variable.
                python -m scripts.youtube_cc verify
  3. import   a media file YOU supply for a verified video, trimmed to a
              segment, processed under upload conditions (+ foot points for squats);
              writes results/form_dataset/<exercise>/<clip>/ with review_sheet.jpg
                python -m scripts.youtube_cc import --id VIDEO_ID --file clip.mp4 --start 12 --end 40
              own recording (consent instead of licence):
                python -m scripts.youtube_cc own --name anas_squat1 --exercise squat --view side --consent "..."
                python -m scripts.youtube_cc import --id own_anas_squat1 --file my.mp4 --start 0 --end 30
  4. review   look at review_sheet.jpg, then record the decision
                python -m scripts.youtube_cc review --clip yt_... --label good --reviewer "Name" [--exclude-reps 3,7]
  5. status   list everything and what each item still needs
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from offline_analysis import external_clips as ec

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT/'results/form_dataset'
RAW = ROOT/'data/external/youtube/raw'


def trim_and_normalize(source, folder, start, end):
    """Segment [start, end] s -> normalized.mp4 at upload conditions (15 fps, 960 px)."""
    from scripts.review_uploaded_video import normalize, transcode
    if not 0 <= start < end or end - start > 120:
        raise SystemExit('Segment must be 0 <= start < end, at most 120 s long')
    trimmed = folder/'segment.mp4'
    transcode(['-ss', f'{start:.3f}', '-to', f'{end:.3f}', '-i', str(source), '-map', '0:v:0', '-an',
               '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(trimmed)])
    frames = normalize(trimmed, folder/'normalized.mp4', 'auto')
    trimmed.unlink()
    return frames


def extract(folder, exercise):
    from offline_analysis.smoothing import add_rts_to_pose
    from scripts.extract_keypoints import KeypointExtractor
    pose = KeypointExtractor(skip=1).extract(str(folder/'normalized.mp4'), refine=True)
    if pose is None:
        return False
    np.savez_compressed(folder/'pose.npz', **add_rts_to_pose(pose, cfr_fps=15))
    if exercise == 'squat':
        from scripts.extract_feet import build_extractor
        feet = build_extractor().extract(str(folder/'normalized.mp4'), refine=True)
        if feet is not None:
            np.savez_compressed(folder/'feet.npz', version='halpe26_raw_v1', keypoints=feet['keypoints'],
                                scores=feet['scores'], frame_ids=feet['frame_ids'], layout='halpe26')
    return True


def analyse(folder, exercise, view):
    if exercise == 'squat':
        from offline_analysis.squat_form import analyse_pose_file
        return analyse_pose_file(folder/'pose.npz', view=view if view in ('side', 'front') else None)
    from offline_analysis.form_norms import analyse_pose_file
    return analyse_pose_file(folder/'pose.npz')


def review_sheet(folder, reps, path):
    """One row per detected rep: start, bottom (middle) and end frames, numbered."""
    import cv2
    cap = cv2.VideoCapture(str(folder/'normalized.mp4'))
    rows = []
    try:
        for number, rep in enumerate(reps, 1):
            tiles = []
            for label, t in (('start', rep['start_sec']), ('middle', (rep['start_sec'] + rep['end_sec']) / 2),
                             ('end', rep['end_sec'])):
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * 15))
                ok, frame = cap.read()
                if not ok:
                    frame = np.zeros((240, 320, 3), np.uint8)
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (round(w * 240 / h), 240))
                cv2.putText(frame, f'rep {number} {label} {t:.1f}s', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                tiles.append(frame)
            rows.append(np.hstack(tiles))
    finally:
        cap.release()
    if not rows:
        return False
    width = max(r.shape[1] for r in rows)
    cv2.imwrite(str(path), np.vstack([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]))
    return True


def cmd_import(args):
    registry = ec.load()
    entry = registry['videos'].get(args.id)
    if entry is None:
        raise SystemExit('Unknown id: add it first')
    if not ec.importable(entry):
        raise SystemExit(f'Not importable: licence status is {entry["licence"]["status"]}. '
                         'Only YouTube CC BY (verified) or own recordings with consent can enter the dataset.')
    source = Path(args.file).resolve()
    if not source.is_file():
        raise SystemExit('Media file not found')
    from scripts.audit_exercise_collection import sha256
    digest = sha256(source)
    stored = RAW/f'{entry["id"]}{source.suffix.lower()}'
    if stored.exists() and sha256(stored) != digest:
        raise SystemExit('A different file is already stored for this id')
    stored.parent.mkdir(parents=True, exist_ok=True)
    if not stored.exists():
        shutil.copy2(source, stored)
    folder = DATASET/entry['exercise']/ec.clip_name(entry, args.start, args.end)
    if folder.exists():
        raise SystemExit(f'Clip already imported: {folder.name}')
    folder.mkdir(parents=True)
    frames = trim_and_normalize(stored, folder, args.start, args.end)
    meta = ec.clip_meta(entry, start=args.start, end=args.end, source_sha256=digest, exercise=entry['exercise'])
    ok = extract(folder, entry['exercise'])
    meta.update(pose='available' if ok else 'unavailable', normalized_frames=frames)
    if ok:
        analysis = analyse(folder, entry['exercise'], entry['view'])
        meta.update(detected_reps=len(analysis['reps']), measured_view=analysis.get('view'),
                    shoulder_ratio=analysis.get('shoulder_ratio'))
        review_sheet(folder, analysis['reps'], folder/'review_sheet.jpg')
    (folder/'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    entry.setdefault('clips', []).append(folder.name)
    ec.save(registry)
    print(json.dumps(dict(clip=folder.name, pose=meta['pose'], detected_reps=meta.get('detected_reps'),
                          declared_view=entry['view'], measured_view=meta.get('measured_view'),
                          review_sheet=str(folder/'review_sheet.jpg'), label='pending'), indent=2))


def find_clip(name):
    for exercise in ec.EXERCISES:
        folder = DATASET/exercise/name
        if (folder/'meta.json').exists():
            return folder
    raise SystemExit(f'Clip not found: {name}')


def cmd_review(args):
    folder = find_clip(args.clip)
    meta = json.loads((folder/'meta.json').read_text(encoding='utf-8'))
    excluded = [int(x) for x in args.exclude_reps.split(',')] if args.exclude_reps else []
    updated = ec.review(meta, label=args.label, reviewer=args.reviewer, exclude_reps=excluded, note=args.note or '')
    (folder/'meta.json').write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{folder.name}: {updated["label"]} by {updated["review"]["reviewer"]}'
          + (f', excluded reps {excluded}' if excluded else ''))


def cmd_status(_):
    registry = ec.load()
    for vid, entry in sorted(registry['videos'].items()):
        clips = []
        for name in entry.get('clips', []):
            meta = json.loads((DATASET/entry['exercise']/name/'meta.json').read_text(encoding='utf-8'))
            clips.append(f'{name}={meta["label"]}')
        need = ('verify licence' if entry['licence']['status'] == 'unverified' else
                'refused: not CC BY' if not ec.importable(entry) else
                'import a file' if not clips else
                'review' if any(c.endswith('=pending') for c in clips) else 'done')
        print(f'{vid:16} {entry["exercise"]:7} {entry["view"]:9} {entry["licence"]["status"]:24} next: {need:20} {" ".join(clips)}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('add'); a.add_argument('--exercise', required=True, choices=ec.EXERCISES)
    a.add_argument('--view', required=True, choices=ec.VIEWS); a.add_argument('--note', default='')
    a.add_argument('urls', nargs='+')
    sub.add_parser('verify')
    d = sub.add_parser('decide', help='record the owner\'s decision to use a standard-licence video privately')
    d.add_argument('--exercise', required=True, choices=ec.EXERCISES); d.add_argument('--view', required=True, choices=ec.VIEWS)
    d.add_argument('--decision', required=True); d.add_argument('--channel', required=True, help='channel name (one channel = one person)')
    d.add_argument('url')
    o = sub.add_parser('own'); o.add_argument('--name', required=True)
    o.add_argument('--exercise', required=True, choices=ec.EXERCISES); o.add_argument('--view', required=True, choices=ec.VIEWS)
    o.add_argument('--consent', required=True)
    i = sub.add_parser('import'); i.add_argument('--id', required=True); i.add_argument('--file', required=True)
    i.add_argument('--start', type=float, required=True); i.add_argument('--end', type=float, required=True)
    r = sub.add_parser('review'); r.add_argument('--clip', required=True)
    r.add_argument('--label', required=True, choices=('good', 'bad', 'rejected'))
    r.add_argument('--reviewer', required=True); r.add_argument('--exclude-reps'); r.add_argument('--note')
    sub.add_parser('status')
    args = p.parse_args(argv)
    if args.command == 'add':
        registry = ec.load()
        for url in args.urls:
            entry = ec.add(registry, url, exercise=args.exercise, view=args.view, note=args.note)
            print('added', entry['id'], entry['licence']['status'])
        ec.save(registry)
    elif args.command == 'verify':
        registry = ec.load()
        result = ec.verify(registry)
        ec.save(registry)
        for vid, status in result.items():
            print(vid, status)
        if not result:
            print('Nothing to verify.')
    elif args.command == 'decide':
        registry = ec.load()
        entry = ec.owner_decision(registry, args.url, exercise=args.exercise, view=args.view, decision=args.decision)
        entry.setdefault('channel_id', 'name:' + args.channel)
        entry.setdefault('channel', args.channel)
        ec.save(registry)
        print('recorded', entry['id'], entry['licence']['status'], 'redistribution:', entry['licence']['redistribution'])
    elif args.command == 'own':
        registry = ec.load()
        entry = ec.add_own(registry, args.name, exercise=args.exercise, view=args.view, consent=args.consent)
        ec.save(registry)
        print('added', entry['id'])
    elif args.command == 'import':
        cmd_import(args)
    elif args.command == 'review':
        cmd_review(args)
    else:
        cmd_status(args)


if __name__ == '__main__':
    sys.exit(main())
