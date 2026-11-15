"""
scripts/extract_keypoints.py
════════════════════════════
المرحلة الأولى: استخراج الـ keypoints من الفيديوهات

المدخل:   data/raw/{exercise}/{video}.mp4
المخرج:   data/processed/{exercise}/{video}.npz
          keypoints (N,17,2)  scores (N,17)  frame_ids (N,)

Strategy
────────
  • Locked bbox: YOLO runs once on the first 30 frames, locks onto the largest
    person (closest to camera = the one exercising), then RTMPose uses that
    fixed bbox for every frame.  YOLO never runs again → no jumping to
    background people, ~3× faster.

  • Kalman smoothing: raw RTMPose keypoints are passed through the SAME
    KalmanKeypoints filter main.py uses at live inference, in temporal order,
    called identically (smooth(kp), no scores).  This guarantees the .npz files
    used for labeling and training carry the exact smoothed signal the model
    sees at runtime — eliminating the train/serve jitter mismatch.

Usage
─────
  python scripts/extract_keypoints.py --overwrite
  python scripts/extract_keypoints.py --skip 1 --overwrite
  python scripts/extract_keypoints.py --no-smooth        # raw (not recommended)
"""

from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from exercises import Exercise
from detector  import PersonDetector
from pose      import PoseEstimator
from tracker   import PersonTracker
from utils     import select_largest_bbox, KalmanKeypoints

EXERCISE_NAMES = [e.value for e in Exercise]
SUPPORTED_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ══════════════════════════════════════════════════════════════════════════════
#  Extractor
# ══════════════════════════════════════════════════════════════════════════════

class KeypointExtractor:
    """
    Locked-bbox + the live keypoint gate (KalmanKeypoints).

    NOTE: KalmanKeypoints does not smooth as tuned (see utils.py, MEASURED
    BEHAVIOUR): 'keypoints' are the raw points with spikes rejected and stale
    joints zeroed. 'raw_keypoints' are stored too for offline RTS smoothing.

    CRITICAL — train/inference parity
    ──────────────────────────────────
    Keypoints pass through the SAME KalmanKeypoints filter main.py applies
    live, in temporal order, called the same way (smooth(kp), no scores).
    A fresh filter is created per video (it is stateful and must reset at
    each video boundary).  Keypoints stay in original full-frame pixel coords.
    """

    def __init__(self, det_conf: float = 0.45, skip: int = 1,
                 smooth: bool = True, detector: str = 'yolo') -> None:
        """detector: 'yolo' (YOLOv8n, default, used live) or 'rtmdet' (RTMDet-m person
        detector shipped with mmpose; uploads). Penn Action push-ups: the athlete on the
        floor is found in 96.3% of frames by RTMDet-m at 0.5 vs 67.5% by YOLOv8n at 0.45."""
        if detector not in ('yolo', 'rtmdet'):
            raise ValueError('detector must be yolo or rtmdet')
        if detector == 'yolo':
            print("[Extractor] Loading YOLOv8 …")
            self.detector = PersonDetector(conf_threshold=det_conf)
        print("[Extractor] Loading RTMPose …")
        self.pose = PoseEstimator()
        if detector == 'rtmdet':
            self.detector = RTMDetPersons(self.pose._inferencer.inferencer.detector)
        self.skip   = skip
        self.smooth = smooth

    def extract(self, video_path: str, follow_person: bool = False, subject_region=None,
                target: str = 'largest', refine: bool = False) -> Optional[dict]:
        """target: 'largest' (default) or 'horizontal' (push-ups: the largest person whose TORSO
        is within 45 deg of horizontal, so a standing or sitting bystander is not picked;
        falls back to the largest).

        refine: keep the locked PERSON but give the pose model a tight box each frame:
        the detection overlapping the previous box most (IoU >= 0.3), else the previous box.
        With the box honoured (POSEFIX-3) the static lock box was loose: Penn Action median
        elbow error rose from 10.5 to 14.5 deg."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"  [WARN] Cannot open: {video_path}")
            return None

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps   = cap.get(cv2.CAP_PROP_FPS)
        print(f"  Frames: {total}  FPS: {fps:.1f}  Skip: {self.skip}")

        # ── Step 1: Lock on the target person once ────────────────────────────
        tracker = PersonTracker() if follow_person else None
        locked_bbox = None
        if tracker is None:
            locked_bbox = self._find_target_bbox(cap, max_search_frames=30, target=target)
            if locked_bbox is None:
                print("  [WARN] Could not detect a person in first 30 frames.")
                cap.release()
                return None

        # ── Step 2: Restart from frame 0 ──────────────────────────────────────
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Fresh Kalman for THIS video (stateful — resets per video).
        # Called exactly as main.py: smooth(kp), keypoints only, no scores.
        kalman = KalmanKeypoints() if self.smooth else None

        keypoints_list: List[np.ndarray] = []
        raw_list:       List[np.ndarray] = []   # pre-Kalman, for offline two-pass smoothing
        scores_list:    List[np.ndarray] = []
        frame_ids_list: List[int]        = []

        frame_idx = 0
        processed = 0
        refined = None
        decoder_times = []
        track_ids = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % self.skip == 0:
                bbox, track_id = locked_bbox, 0
                if refine and tracker is None:
                    previous = refined if refined is not None else locked_bbox
                    best, best_iou = None, .3
                    for det in self.detector.detect(frame) or []:
                        overlap = _box_iou(previous, det[:4])
                        if overlap >= best_iou:
                            best, best_iou = tuple(det[:4]), overlap
                    refined = best if best is not None else previous
                    bbox = refined
                if tracker is not None:
                    boxes = self.detector.detect(frame)
                    if subject_region is not None:
                        left,top,right,bottom = subject_region
                        h,w = frame.shape[:2]
                        boxes = [b for b in boxes if left <= (b[0]+b[2])/(2*w) <= right and
                                 top <= (b[1]+b[3])/(2*h) <= bottom]
                    track = tracker.update(boxes)
                    bbox = track.bbox if track.state == "tracking" else None
                    track_id = track.track_id
                result = self.pose.estimate_with_scores(frame, bbox) if bbox is not None else None

                if result is not None:
                    kp, sc = result
                    raw_list.append(np.array(kp, dtype=np.float32, copy=True))

                    # Kalman smoothing — identical to live inference path.
                    # main.py: kp = self._smoother.smooth(kp)
                    if kalman is not None:
                        if tracker and track_ids and (track_id != track_ids[-1] or frame_idx - frame_ids_list[-1] != self.skip):
                            kalman.reset()
                        kp = kalman.smooth(kp)

                    keypoints_list.append(kp)
                    scores_list.append(sc)
                    frame_ids_list.append(frame_idx)
                    decoder_times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
                    track_ids.append(track_id)
                    processed += 1

                    if processed % 50 == 0:
                        print(f"  Processed {processed} frames …", end="\r")

            frame_idx += 1

        cap.release()
        tag = "Kalman ON" if self.smooth else "Kalman OFF (raw)"
        print(f"  ✓ Extracted {processed} valid frames from {frame_idx} total  [{tag}]")

        if processed < 10:
            print(f"  [WARN] Too few frames ({processed}), skipping.")
            return None

        t = np.asarray(decoder_times, dtype=np.float64)
        clock_valid = bool(np.isfinite(t).all() and (t >= 0).all() and (np.diff(t) > 0).all())
        return {
            "keypoints": np.array(keypoints_list,  dtype=np.float32),
            "raw_keypoints": np.array(raw_list,     dtype=np.float32),
            "scores":    np.array(scores_list,      dtype=np.float32),
            "frame_ids": np.array(frame_ids_list,   dtype=np.int32),
            "nominal_fps": np.array(fps, dtype=np.float64),
            "decoder_seconds": t if clock_valid else np.full_like(t, np.nan),
            "decoder_clock_valid": np.array(clock_valid),
            "track_ids": np.array(track_ids, dtype=np.int32),
            "follow_person": np.array(follow_person),
            "subject_region": np.array(subject_region if subject_region else [], dtype=np.float32),
        }

    def _find_target_bbox(self, cap, max_search_frames: int = 30, target: str = 'largest') -> Optional[tuple]:
        """Scan first frames, return the largest bbox (target='largest') or the largest
        horizontal one (target='horizontal', falling back to the largest when none is)."""
        if target not in ('largest', 'horizontal'):
            raise ValueError('target must be largest or horizontal')
        candidates = []
        for i in range(max_search_frames):
            ret, frame = cap.read()
            if not ret:
                break
            for bbox in self.detector.detect(frame) or []:
                x1, y1, x2, y2 = bbox[:4]
                horizontal = None
                # Torso direction from the pose inside this box, on every 5th frame
                # (pose per candidate costs ~20 ms; the lock is chosen once per video).
                if target == 'horizontal' and i % 5 == 0:
                    horizontal = torso_is_horizontal(self.pose.estimate_with_scores(frame, (x1, y1, x2, y2)))
                candidates.append(((x2 - x1) * (y2 - y1), horizontal, (x1, y1, x2, y2)))
        return pick_target(candidates, target)


class RTMDetPersons:
    """Person boxes from mmpose's RTMDet-m detector, same interface as PersonDetector.detect
    (largest first). The detector object is kept even if the pose model is swapped later."""

    def __init__(self, det_inferencer, conf_threshold: float = 0.5):
        self._det, self.conf_threshold = det_inferencer, conf_threshold

    def detect(self, frame):
        p = self._det(frame, return_datasamples=True)['predictions'][0].pred_instances.cpu().numpy()
        keep = (p.labels == 0) & (p.scores >= self.conf_threshold)
        boxes = [tuple(int(v) for v in b) for b in p.bboxes[keep]]
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes


def _box_iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.


def torso_is_horizontal(result, max_tilt_deg=45., min_score=.3):
    """Mid-shoulder to mid-hip line within max_tilt_deg of horizontal; None when not visible."""
    if result is None:
        return None
    kp, sc = np.asarray(result[0], dtype=float), np.asarray(result[1], dtype=float)
    if kp.shape[0] < 13 or (sc[[5, 6, 11, 12]] < min_score).all():
        return None
    shoulders = [j for j in (5, 6) if sc[j] >= min_score]
    hips = [j for j in (11, 12) if sc[j] >= min_score]
    if not shoulders or not hips:
        return None
    dx, dy = kp[shoulders].mean(axis=0) - kp[hips].mean(axis=0)
    tilt = np.degrees(np.arctan2(abs(dy), abs(dx)))
    return bool(tilt <= max_tilt_deg)


def pick_target(candidates, target='largest'):
    """candidates: (area, torso_horizontal or None, bbox). Push-ups: the torso of a body in a
    plank is near horizontal; a standing or sitting bystander's is not, and is often LARGER
    (Penn Action: the largest-box lock followed a bystander in 41 of 187 push-up clips)."""
    if not candidates:
        return None
    pool = [c for c in candidates if c[1] is True] if target == 'horizontal' else []
    return max(pool or candidates, key=lambda c: c[0])[2]


# ══════════════════════════════════════════════════════════════════════════════
#  Dataset scanner
# ══════════════════════════════════════════════════════════════════════════════

def scan_videos(data_dir: Path) -> List[Tuple[str, str, Path]]:
    entries = []
    for exercise_dir in sorted(data_dir.iterdir()):
        if not exercise_dir.is_dir():
            continue
        ex_name = exercise_dir.name.lower()
        if ex_name not in EXERCISE_NAMES:
            print(f"[WARN] Unknown exercise folder: {ex_name}  (skipping)")
            continue
        for video_file in sorted(exercise_dir.iterdir()):
            if video_file.suffix.lower() in SUPPORTED_EXTS:
                entries.append((ex_name, video_file.stem, video_file))
    return entries


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",  default="data/raw")
    parser.add_argument("--out-dir",   default="data/processed")
    parser.add_argument("--exercise", choices=EXERCISE_NAMES, action="append",
                        help="Only process these exercises (repeatable)")
    parser.add_argument("--video-id", action="append", help="Only process these exact video filename stems (repeatable)")
    parser.add_argument("--follow-person", action="store_true",
                        help="Detect each sampled frame, skipping title cards and unconfirmed tracks")
    parser.add_argument("--subject-region", nargs=4, type=float, metavar=("LEFT","TOP","RIGHT","BOTTOM"),
                        help="Only follow person boxes centered in this normalized region of one video")
    parser.add_argument("--limit-per-exercise", type=int,
                        help="Process at most this many not-yet-extracted videos per exercise")
    parser.add_argument("--skip",      type=int,   default=1,
                        help="Process every N-th frame. Default 1 = all frames "
                             "(use 2 only for >60fps footage).")
    parser.add_argument("--det-conf",  type=float, default=0.45)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-smooth", action="store_true",
                        help="Disable Kalman smoothing (store raw keypoints). "
                             "NOT recommended — breaks train/inference parity.")
    args = parser.parse_args()
    if args.subject_region:
        l,t,r,b = args.subject_region
        if not (args.follow_person and len(args.video_id or []) == 1 and args.exercise and
                len(args.exercise) == 1 and 0 <= l < r <= 1 and 0 <= t < b <= 1):
            parser.error("--subject-region requires --follow-person, one exercise/video ID and valid [0,1] bounds")
    if args.skip < 1 or (args.limit_per_exercise is not None and args.limit_per_exercise < 1):
        parser.error("skip and limit-per-exercise must be positive")

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)

    if not data_dir.exists():
        print(f"[ERROR] data-dir not found: {data_dir}")
        sys.exit(1)

    videos = scan_videos(data_dir)
    metadata_dir = data_dir.parent / "metadata"
    if metadata_dir.is_dir():
        allowed, hashes = [], set()
        for ex, video_id, path in videos:
            sidecar = metadata_dir / (video_id + ".json")
            if not sidecar.is_file():
                print(f"[SKIP] missing provenance: {video_id}")
                continue
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if metadata.get("review") in ("rejected", "needs_segmentation"):
                print(f"[SKIP] review={metadata['review']}: {video_id}")
                continue
            digest = metadata.get("sha256")
            if digest in hashes:
                print(f"[SKIP] duplicate source: {video_id}")
                continue
            if digest:
                hashes.add(digest)
            allowed.append((ex, video_id, path))
        videos = allowed
    if args.exercise:
        videos = [v for v in videos if v[0] in args.exercise]
    if args.video_id:
        videos = [v for v in videos if v[1] in args.video_id]
    if args.limit_per_exercise is not None:
        selected = []
        for ex in EXERCISE_NAMES:
            pending = [v for v in videos if v[0] == ex and
                       (args.overwrite or not (out_dir / ex / (v[1] + ".npz")).exists())]
            selected.extend(pending[:args.limit_per_exercise])
        videos = selected
        if not videos:
            print("No pending videos in selection.")
            return
    if not videos:
        print(f"[ERROR] No videos found under {data_dir}")
        sys.exit(1)

    print(f"\n[INFO] Found {len(videos)} videos")
    print(f"[INFO] Output → {out_dir}")
    print(f"[INFO] Smoothing: {'ON (Kalman, matches live)' if not args.no_smooth else 'OFF (raw)'}\n")

    extractor = KeypointExtractor(
        det_conf=args.det_conf, skip=args.skip, smooth=not args.no_smooth
    )
    stats = {"ok": 0, "skip": 0, "fail": 0}

    for ex_name, video_id, video_path in videos:
        out_ex_dir = out_dir / ex_name
        out_ex_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_ex_dir / f"{video_id}.npz"

        if out_file.exists() and not args.overwrite:
            print(f"[SKIP] {ex_name}/{video_id}")
            stats["skip"] += 1
            continue

        print(f"\n[EXTRACT] {ex_name} / {video_id}")
        result = extractor.extract(str(video_path), follow_person=args.follow_person, subject_region=args.subject_region)
        if result is None:
            stats["fail"] += 1
            continue

        np.savez_compressed(
            out_file,
            **result,
            exercise  = np.array(ex_name),
            video_id  = np.array(video_id),
        )
        print(f"  Saved → {out_file}  ({len(result['frame_ids'])} frames)")
        stats["ok"] += 1

    print(f"\n{'═'*50}")
    print(f"  Done.  OK:{stats['ok']}  Skipped:{stats['skip']}  Failed:{stats['fail']}")
    print(f"{'═'*50}\n")


if __name__ == "__main__":
    main()
