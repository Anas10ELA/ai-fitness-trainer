"""Replay existing pull-up/push-up labels; diagnostic, NOT a held-out benchmark.

Run: python -m scripts.audit_upper_body. Does not change labels or checkpoints.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dl_engine import DLEngine, _ModeVoteSmoother, _RepCounterFSM, _fsm_timing_for
from rep_policy import resolve_rep_policy
from scripts.audit_exercise_collection import EXT, sha256
from scripts.phase_pilot import score_states
from scripts.train_dl_v4 import apply_merge

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/upper_body_audit"
EXERCISES = ("pullup", "pushup")


def replay(engine, keypoints, frame_ids, fps):
    engine.reset()
    states = []
    for i, kp in enumerate(keypoints):
        if i and frame_ids[i] != frame_ids[i-1] + 1:
            engine.reset_window()
        result = engine.update(kp, infer_fps=fps)
        if not result.ready:
            raise ValueError("Checkpoint could not predict a frame")
        states.append(engine.state_names.index(result.state_name))
    return np.array(states), result.reps


def oracle_count(exercise, names, truth, frame_ids, fps):
    timing = _fsm_timing_for(exercise)
    counter = _RepCounterFSM(exercise, names, require_closed=True,
        open_dwell_sec=timing["open_dwell"], away_dwell_sec=timing["away_dwell"],
        cooldown_sec=timing["cooldown"], away_min_sec=timing["away_min"], default_fps=fps)
    smoother = _ModeVoteSmoother(5)
    for i, state in enumerate(truth):
        if i and frame_ids[i] != frame_ids[i-1] + 1:
            counter._reset_dynamic()
            smoother.reset()
        counter.update(names[smoother.push(int(state))], fps=fps)
    return counter.reps


def load_labeled(exercise, path):
    pose_path = ROOT / "data/processed" / exercise / path.name
    raw = ROOT / "data/raw" / exercise / (path.stem + ".mp4")
    # Legacy local annotations use object string arrays; never load downloaded pickle data.
    with np.load(path, allow_pickle=True) as labels, np.load(pose_path, allow_pickle=False) as pose:
        kp, ids = pose["keypoints"], pose["frame_ids"]
        states, names = labels["frame_states"], labels["state_names"].tolist()
        starts, ends = labels["rep_starts"], labels["rep_ends"]
        if (not len(kp) or kp.shape != (len(states),17,2) or states.shape != (len(kp),)
                or states.dtype.kind not in "iu" or ids.dtype.kind not in "iu"
                or not np.isfinite(kp).all() or ids.shape != states.shape or np.any(np.diff(ids) <= 0)
                or np.any((states < 0) | (states >= len(names))) or starts.shape != ends.shape
                or np.any(starts < 0) or np.any(ends >= len(kp)) or np.any(ends < starts)):
            raise ValueError("Invalid pose, states or rep bounds")
        states, names = apply_merge(names, states, exercise)
        labeled_reps = len(starts)
    cap = cv2.VideoCapture(str(raw))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Missing source FPS")
    return kp, ids, states, names, labeled_reps, fps, raw, pose_path


def inventory(exercise):
    batch = ROOT / "data/external/fitness_batch"
    split_path = ROOT / "results/data_collection/subject_split.csv"
    with split_path.open(encoding="utf-8-sig") as f:
        splits = {r["id"]:r["split"] for r in csv.DictReader(f)}
    counts, pending = {}, []
    for origin, base in (("legacy",ROOT / "data"), ("external",batch)):
        videos = [p for p in sorted((base / "raw" / exercise).glob("*")) if p.suffix.lower() in EXT]
        counts[origin + "_raw"] = len(videos)
        counts[origin + "_pose"] = sum((base / "processed" / exercise / (p.stem + ".npz")).is_file() for p in videos)
        for path in videos:
            if origin == "legacy" and (ROOT / "data/labeled_v2" / exercise / (path.stem + ".npz")).exists():
                continue
            side = base / "metadata" / (path.stem + ".json")
            meta = json.loads(side.read_text(encoding="utf-8")) if side.is_file() else {}
            split = splits.get(path.stem, "unassigned")
            pose = (base / "processed" / exercise / (path.stem + ".npz")).is_file()
            action = "review_rgb_then_label_phases" if pose else "review_rgb_then_extract_pose"
            if split == "test":
                action = "reserved_test_do_not_train"
            elif meta.get("review") in ("rejected", "needs_segmentation"):
                action = "review_source_status"
            pending.append(dict(exercise=exercise, origin=origin, video=path.stem, split=split,
                                action=action, variant=meta.get("variant", ""),
                                clip_form=meta.get("clip_form", ""), source=meta.get("landing", "")))
    return counts, pending


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(status="diagnostic_replay_not_held_out", checkpoint_training_membership="unknown",
                  caveats=["Legacy annotations have not been independently reviewed here",
                           "Checkpoint does not store training source identities",
                           "Recorded playback FPS may differ from real movement speed",
                           "Counts alone do not validate event timing or form quality"], exercises={})
    notes_path = ROOT / "data/annotations/upper_body_screening_v1.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8"))["clips"]
    notes = {(c["exercise"],c["video"]):c for c in notes}
    report["sampled_visual_notes_sha256"] = sha256(notes_path)
    rows, queue = [], []
    for ex in EXERCISES:
        counts, pending = inventory(ex)
        queue.extend(pending)
        require_closed, away_min = resolve_rep_policy(ex)
        engines = {name:DLEngine(ex, checkpoint_dir=str(ROOT / "checkpoints_v3"), device="cpu",
                                smooth_window=5, require_closed=strict, away_min_sec=away_min)
                   for name, strict in (("app_default",require_closed), ("require_peak",True))}
        if not all(e.is_loaded for e in engines.values()):
            raise RuntimeError(f"Missing checkpoint: {ex}")
        checkpoint = ROOT / "checkpoints_v3" / f"dl_model_{ex}.pt"
        stored = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metrics = dict(inventory=counts, checkpoint_sha256=sha256(checkpoint),
                       stored_test_frame_accuracy=float(stored["test_acc"]),
                       app_require_closed=require_closed, app_away_min_sec=away_min,
                       state_names=engines["app_default"].state_names, clips=[], rejected=[])
        for path in sorted((ROOT / "data/labeled_v2" / ex).glob("*.npz")):
            try:
                kp, ids, truth, names, n_reps, fps, raw, pose = load_labeled(ex, path)
                if names != metrics["state_names"]:
                    raise ValueError("Checkpoint vocabulary differs")
            except (ValueError, OSError, KeyError) as exc:
                metrics["rejected"].append(dict(video=path.stem, reason=str(exc)))
                continue
            item = dict(exercise=ex, video=path.stem, frames=len(kp), labeled_reps=n_reps,
                        nominal_fps=fps, gaps=int(np.count_nonzero(np.diff(ids) != 1)),
                        raw_sha256=sha256(raw), label_sha256=sha256(path), pose_sha256=sha256(pose))
            note = notes.get((ex,path.stem), {})
            if note and any(item[k] != note[k] for k in ("raw_sha256", "pose_sha256")):
                raise ValueError(f"Source changed since sampled visual review: {path}")
            item.update(visual_review="sampled_rgb_only" if note else "not_visually_reviewed_here",
                        variant=note.get("variant", "unknown"), review_action=note.get("action", ""),
                        review_note=note.get("note", ""))
            for mode, engine in engines.items():
                pred, reps = replay(engine, kp, ids, fps)
                item[mode + "_reps"] = reps
                item[mode + "_abs_count_error"] = abs(reps-n_reps)
                if mode == "app_default":
                    item["phase_metrics"] = score_states(truth, pred, len(names))
            item["oracle_phase_reps"] = oracle_count(ex, names, truth, ids, fps)
            metrics["clips"].append(item)
            rows.append({k:v for k,v in item.items() if k != "phase_metrics"})
        clips = metrics["clips"]
        if not clips:
            raise RuntimeError(f"No valid labeled clips for {ex}")
        metrics["summary"] = dict(
            labeled_sources=len(clips), labeled_frames=sum(c["frames"] for c in clips),
            labeled_reps=sum(c["labeled_reps"] for c in clips),
            app_default_reps=sum(c["app_default_reps"] for c in clips),
            require_peak_reps=sum(c["require_peak_reps"] for c in clips),
            oracle_phase_reps=sum(c["oracle_phase_reps"] for c in clips),
            app_count_mae=float(np.mean([c["app_default_abs_count_error"] for c in clips])),
            peak_count_mae=float(np.mean([c["require_peak_abs_count_error"] for c in clips])),
            diagnostic_source_mean_balanced_accuracy=float(np.mean([
                c["phase_metrics"]["balanced_accuracy_present_states"] for c in clips])))
        report["exercises"][ex] = metrics
        print(ex, json.dumps(metrics["summary"]), flush=True)
    label_queue = [r for r in rows if r["review_action"] or r["app_default_abs_count_error"]
                   or r["oracle_phase_reps"] != r["labeled_reps"]]
    for name, data in (("replay.csv", rows), ("annotation_queue.csv", queue),
                       ("label_review_queue.csv", label_queue)):
        with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]) if data else list(rows[0]))
            writer.writeheader()
            writer.writerows(data)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
