"""RGB source-group screening and label-consistency audit before phase training."""
import json
from pathlib import Path

import cv2
import numpy as np

from offline_analysis.segmentation import canonical_phases, segment_repetitions
from scripts.audit_exercise_collection import sha256


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/pullup_phase_v1'
LABELS = ROOT / 'results/upper_body_review/training_view/pullup'


def audit():
    rows = []
    paths = sorted(LABELS.glob('*.npz'))
    for first in range(0, len(paths), 6):
        page = paths[first:first+6]
        canvas = np.zeros((len(page)*140, 8*155, 3), np.uint8)
        for j, path in enumerate(page):
            raw = ROOT / 'data/raw/pullup' / (path.stem + '.mp4')
            pose = ROOT / 'data/processed/pullup' / path.name
            cap = cv2.VideoCapture(str(raw))
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                for k, frame_id in enumerate(np.linspace(0, n-1, 8).astype(int)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id))
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f'Cannot decode {raw}:{frame_id}')
                    h, w = frame.shape[:2]
                    scale = min(155/w, 110/h)
                    frame = cv2.resize(frame, (max(1,round(w*scale)), max(1,round(h*scale))))
                    y, x = j*140, k*155
                    canvas[y:y+frame.shape[0], x:x+frame.shape[1]] = frame
                    cv2.putText(canvas, str(frame_id), (x+3,y+122), 0, .4, (0,220,255), 1)
                cv2.putText(canvas, path.stem, (3,j*140+137), 0, .4, (255,255,255), 1)
            finally:
                cap.release()
            with np.load(path, allow_pickle=True) as label, np.load(pose, allow_pickle=False) as points:
                phases = canonical_phases(label['frame_states'], label['state_names'], 'pullup')
                ids = points['frame_ids']
                segments = np.cumsum(np.r_[True, np.diff(ids) != 1]) - 1
                reps, rejected = segment_repetitions(ids/fps, phases, segments)
                rows.append(dict(video=path.stem, nominal_fps=fps, rows=len(phases),
                    state_counts=np.bincount(phases, minlength=4).tolist(),
                    declared_reps=len(label['rep_ends']), phase_complete_cycles=len(reps),
                    phase_completion_rows=[r.end for r in reps], declared_completion_rows=label['rep_ends'].tolist(),
                    gaps=int(np.sum(np.diff(ids) != 1)), rejected_cycles=rejected,
                    boundary_reviewed=bool(label.get('boundary_reviewed', False)),
                    raw_sha256=sha256(raw), pose_sha256=sha256(pose), label_sha256=sha256(path)))
        dest = OUT / 'screening' / f'pullup_{first:02d}.jpg'
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dest), canvas):
            raise OSError(dest)
        print(dest, flush=True)
    (OUT / 'source_audit.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(json.dumps([dict(video=r['video'], declared=r['declared_reps'], phase_cycles=r['phase_complete_cycles']) for r in rows]))


if __name__ == '__main__':
    audit()
