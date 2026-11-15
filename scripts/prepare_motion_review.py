"""Propose inspection frames for the three exercises with no v2 phase labels."""
import csv
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks, medfilt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/data_collection"


def candidates(ex, points, scores, ids, fps, knee_height=False):
    for side, joints in (("left", [5, 11, 13]), ("right", [6, 12, 14])):
        shoulder, hip, knee = points[:, joints].transpose(1, 0, 2)
        u, v = shoulder - hip, knee - hip
        length = np.linalg.norm(u, axis=1)
        valid = ((scores[:, joints] >= .30).all(axis=1) &
                 np.any(points[:, joints] != 0, axis=2).all(axis=1) & (length > 2))
        if ex == "high_knees" and knee_height:
            other = 14 if side == "left" else 13
            valid &= (scores[:, other] >= .30) & np.any(points[:, other] != 0, axis=1)
            # Prefer the raised knee over its partner. A near-frontal view
            # foreshortens the thigh, making image-plane hip angles unreliable.
            signal = (points[:, other, 1] - knee[:, 1]) / np.maximum(length, 1e-6)
            height, prominence = .18, .24
        elif ex == "burpee":
            # Horizontal torso is a candidate interval, not proof of a full rep.
            signal = 1 - np.abs(u[:, 1]) / np.maximum(length, 1e-6)
            height, prominence = .50, .35
        else:
            valid &= np.linalg.norm(v, axis=1) > 2
            angle = np.degrees(np.arctan2(np.abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]),
                                          np.sum(u*v, axis=1)))
            signal = 180 - angle
            height, prominence = 55, 25
        indexes = np.flatnonzero(valid & np.isfinite(signal))
        runs = np.split(indexes, np.where((np.diff(indexes) != 1) | (np.diff(ids[indexes]) != 1))[0]+1)
        for run in runs:
            if len(run) < 5:
                continue
            filtered = medfilt(signal[run], 3)
            filtered[[0, -1]] = signal[run][[0, -1]]
            peaks, _ = find_peaks(filtered, height=height, prominence=prominence,
                                  distance=max(1, round(fps*(.5 if ex == "burpee" else .25))))
            for peak in peaks:
                k = run[peak]
                yield side, int(k), int(ids[k]), round(float(scores[k,joints].min()), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knee-height", action="store_true",
                        help="Use relative knee height for High Knees; write a separate candidate file")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/"annotation_queue.csv").open(encoding="utf-8-sig") as f:
        queue = list(csv.DictReader(f))
    counts = {}
    filename = "motion_review_knee_height.csv" if args.knee_height else "motion_review.csv"
    with (OUT/filename).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["exercise","video","cue","side","pose_row_zero_based","source_frame_zero_based",
                    "min_detector_score","status"])
        for row in queue:
            ex = row["exercise"]
            if ex not in {"high_knees", "mountain_climber", "burpee"}:
                continue
            path = ROOT/row["path"]
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            if not 1 <= fps <= 240:
                continue
            with np.load(ROOT/"data/processed"/ex/(path.stem+".npz"), allow_pickle=False) as data:
                events = list(candidates(ex, data["keypoints"], data["scores"], data["frame_ids"], fps, args.knee_height))
            if ex == "burpee":
                # Pick one continuous side convention per video, not two reps.
                sides = [sum(ev[0] == s for ev in events) for s in ("left","right")]
                side = ("left","right")[int(np.argmax(sides))]
                events = [ev for ev in events if ev[0] == side]
            for side, k, frame, score in sorted(events, key=lambda ev: ev[2]):
                cue = "knee_height_peak" if ex=="high_knees" and args.knee_height else "hip_flexion_peak"
                w.writerow([ex,row["path"],"torso_horizontal" if ex=="burpee" else cue,
                            side,k,frame,score,"candidate_only"])
            counts[ex] = counts.get(ex, 0) + len(events)
    print("Candidate events (not verified reps):", counts)


if __name__ == "__main__":
    main()
