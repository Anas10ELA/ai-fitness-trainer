"""Audit assets and write review queues. Does not assign human labels or splits."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exercises import Exercise

BATCH = ROOT / "data/external/fitness_batch"
OUT = ROOT / "results/data_collection"
EXT = {".mp4", ".avi", ".mkv", ".mov", ".webm"}


def rel(p):
    return p.relative_to(ROOT).as_posix()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(name, rows, fields):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def probe(path, thumb=False):
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        samples = []
        for k in (0.1, 0.5, 0.9):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(k*n)))
            ok, frame = cap.read()
            if not ok:
                return {}, None
            if thumb:
                h, w = frame.shape[:2]
                s = min(190 / w, 108 / h)
                tile = np.zeros((108, 190, 3), np.uint8)
                small = cv2.resize(frame, (max(1, round(w*s)), max(1, round(h*s))))
                h, w = small.shape[:2]
                tile[(108-h)//2:(108-h)//2+h, (190-w)//2:(190-w)//2+w] = small
                samples.append(tile)
        if not np.isfinite(fps) or not fps > 0 or n < 3:
            return {}, None
        meta = dict(frames=n, nominal_fps=round(fps, 3), width=int(cap.get(3)), height=int(cap.get(4)))
        return meta, np.hstack(samples) if thumb else None
    finally:
        cap.release()


def inspect_pose(pose, label):
    if not pose.is_file():
        return "missing_pose", {}
    try:
        with np.load(pose, allow_pickle=False) as p:
            kp, conf, ids = (p[k] for k in ("keypoints", "scores", "frame_ids"))
        n = len(ids)
        if (n < 10 or kp.shape != (n, 17, 2) or conf.shape != (n, 17) or ids.shape != (n,)
            or not np.isfinite(kp).all() or not np.isfinite(conf).all() or not np.all(np.diff(ids) > 0)):
            return "inspect_pose", {}
        visible = (conf >= .3) & np.any(kp != 0, axis=2)
        fields = dict(pose_frames=n, visible_fraction=round(visible.mean(), 3))
        if not label.is_file():
            return "label", fields
        with np.load(label, allow_pickle=False) as l:
            states, starts, ends = (l[k] for k in ("frame_states", "rep_starts", "rep_ends"))
        if (states.shape != (n,) or starts.shape != ends.shape or np.any(ends < starts)
            or np.any(starts < 0) or np.any(ends >= n)):
            return "inspect_labels", fields
        return "has_labels", fields
    except (OSError, ValueError, KeyError, EOFError) as e:
        return "inspect_npz", {"note": str(e)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qc = OUT / "previews"
    qc.mkdir(exist_ok=True)
    rows = []
    seen = {}
    summary = []
    for e in Exercise:
        ex = e.value
        local = []
        ext = []
        for folder, bucket, is_new in [(ROOT / "data/raw", local, False), (BATCH / "raw", ext, True)]:
            for path in sorted((folder / ex).glob("*")):
                if path.suffix.lower() not in EXT:
                    continue
                stem = path.stem
                row = dict(exercise=ex, path=rel(path), origin="external" if is_new else "legacy",
                           sha256=sha256(path), source_group=ex + "/" + stem.replace("_aug_flip", ""),
                           subject_group="", reference="not_approved", split="unassigned")
                pose_dir = BATCH / "processed" if is_new else ROOT / "data/processed"
                labs = BATCH / "labels" if is_new else ROOT / "data/labeled_v2"
                stage, fields = inspect_pose(pose_dir / ex / (stem+".npz"), labs / ex / (stem+".npz"))
                row.update(stage=stage, **fields)
                if is_new:
                    side = BATCH / "metadata" / (stem+".json")
                    if not side.exists():
                        row["stage"] = "check_provenance"
                    else:
                        m = json.loads(side.read_text(encoding="utf-8"))
                        row.update({k: m.get(k, "") for k in ("landing", "source", "license", "license_url", "author",
                            "media_url", "subject_group", "view", "clip_form", "variant", "archive_member")})
                        if m.get("review") == "rejected":
                            row["stage"] = "rejected"
                            row["note"] = m.get("rejection_reason", "")
                        elif m.get("review") == "needs_segmentation":
                            row["stage"] = "needs_segmentation"
                        row["parent_id"] = m.get("parent_id", "")
                        if m["sha256"] != row["sha256"]:
                            row["stage"] = "check_hash"
                        else:
                            row["source_group"] = m.get("subject_group") or m["id"]
                    video, preview = probe(path, thumb=True)
                    row.update(video)
                    if not video:
                        row["stage"] = "check_decode"
                    elif preview is not None:
                        cv2.imwrite(str(qc / (stem + ".jpg")), preview)
                    row["review"] = "check exercise, view, cuts and performer before labeling"
                elif "_aug_flip" in stem:
                    row["stage"] = "derived_flip"
                if row["sha256"] in seen:
                    row.update(duplicate_of=seen[row["sha256"]], stage="duplicate")
                else:
                    seen[row["sha256"]] = row["path"]
                bucket.append(row)
        rows.extend(local + ext)
        s = dict(exercise=ex, legacy_raw=len(local), legacy_derived=sum("_aug_flip" in r["path"] for r in local),
                 legacy_labels=sum(r["stage"] == "has_labels" for r in local),
                 ready_to_label=sum(r["stage"] == "label" for r in local),
                 new_files=len(ext), new_unique_decodable=sum("frames" in r and r["stage"] not in
                    ("duplicate", "check_hash", "check_provenance", "rejected") for r in ext),
                 new_pose=sum(bool(r.get("pose_frames")) for r in ext))
        summary.append(s)
    cols = ["exercise","origin","stage","path","sha256","duplicate_of","source_group","subject_group","split",
            "reference","source","landing","license","license_url","author","variant","view","clip_form","parent_id",
            "width","height","nominal_fps","frames","pose_frames","visible_fraction","review","note","media_url","archive_member"]
    write_csv("inventory.csv", rows, cols)
    write_csv("coverage.csv", summary, list(summary[0]))
    counts = {s["exercise"]: s["legacy_labels"] for s in summary}
    queue = sorted((r for r in rows if r["stage"] == "label" and r["origin"] == "legacy"),
                   key=lambda r: (counts[r["exercise"]], -r["visible_fraction"], r["path"]))
    write_csv("annotation_queue.csv", queue, cols)
    write_csv("external_review.csv", [r for r in rows if r["origin"] == "external"], cols)
    originals = [r for r in rows if r["origin"] == "external" and not r.get("parent_id")]
    unique_originals = [r for r in originals if r["stage"] not in ("rejected","duplicate","check_hash","check_provenance","check_decode")]
    lines = ["# Data Collection Audit", "",
             f"New downloaded assets: {len(originals)}; distinct non-rejected decodable originals: {len(unique_originals)}.",
             "Decodability means three sampled positions opened, not exhaustive frame validation.",
             f"Derived temporal crops: {sum(bool(r.get('parent_id')) for r in rows)} (not independent recordings).",
             "All external clips still require phase labels and reference-form review.", "",
             "| Exercise | Legacy raw | Named flips | Existing labels* | Local annotation queue | New files** | New pose files |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for s in summary:
        lines.append("| " + " | ".join(str(s[k]) for k in ("exercise","legacy_raw","legacy_derived",
                     "legacy_labels","ready_to_label","new_files","new_pose")) + " |")
    lines += ["", "* Basic array compatibility checks only, not independent verification of human labels.",
              "** Includes derived clips, duplicates, and rejected candidates; see external_review.csv.",
              "", "## Review Actions", "",
              "- Resolve inspect_labels / inspect_pose entries in inventory.csv before training.",
              "- Use annotation_queue.csv for existing data and external_review.csv for new sources.",
              "- Keep subject/source groups together; do not use the old random video split for this batch.",
              "- Clip-level form pilot: pilot_validation.json. Final test has not been evaluated.",
              "- Read ../../docs/data_collection_ar.md for provenance, methodology and commands."]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("TOTAL", {k: sum(s[k] for s in summary) for k in summary[0] if k != "exercise"})


if __name__ == "__main__":
    main()
