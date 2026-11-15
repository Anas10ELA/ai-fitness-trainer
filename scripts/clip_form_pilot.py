"""Development baseline for Mendeley clip-level form labels, not rep form."""
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results/data_collection"
# Frozen participant IDs, chosen for form/view coverage, before model fitting.
VAL = {"mv:015", "mv:022", "mv:001", "mv:017", "mv:024"}
TEST = {"mv:016", "mv:006", "mv:011", "mv:026", "mv:014"}


def summarize_clip(path, detector, pose):
    c = cv2.VideoCapture(str(path))
    vectors = []
    try:
        n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        for idx in np.unique(np.linspace(.05*n, .94*n, 12).astype(int)):
            c.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = c.read()
            if not ok:
                continue
            boxes = detector.detect(frame)
            if not boxes:
                continue
            prediction = pose.estimate_with_scores(frame, boxes[0])
            if prediction is None:
                continue
            p, s = prediction
            values = []
            for triplets in (((5,7,9),(6,8,10)), ((11,5,7),(12,6,8)),
                             ((5,11,13),(6,12,14)), ((11,13,15),(12,14,16))):
                a,b,d = max(triplets, key=lambda inds: min(s[list(inds)]))
                u,v = p[a]-p[b],p[d]-p[b]
                angle = np.degrees(np.arctan2(abs(u[0]*v[1]-u[1]*v[0]),u@v))
                values.append(angle if min(s[[a,b,d]]) >= .3 and min(np.linalg.norm(u),np.linalg.norm(v)) > 2 else np.nan)
            if np.isfinite(values).sum() >= 2:
                vectors.append(values)
    finally:
        c.release()
    if len(vectors) < 6:
        return None
    a = np.array(vectors)
    return np.concatenate([np.percentile(col[np.isfinite(col)], [10,50,90])
        if np.isfinite(col).sum() >= 3 else np.full(3, np.nan) for col in a.T])


def assign_splits(rows):
    # Identical files under different participant IDs link those identities.
    # Keep the whole connected component together, including its other clips.
    parent = {r["subject_group"]: r["subject_group"] for r in rows}
    def group(x):
        while x != parent[x]:
            x = parent[x]
        return x
    hashes = {}
    for r in rows:
        if not r["subject_group"]:
            raise ValueError("Missing subject ID")
        duplicates = hashes.setdefault(r["sha256"], [])
        if duplicates:
            parent[group(r["subject_group"])] = group(duplicates[0]["subject_group"])
        duplicates.append(r)
    components = {}
    for subject in parent:
        components.setdefault(group(subject), set()).add(subject)
    for r in rows:
        members = components[group(r["subject_group"])]
        r["split_group"] = "|".join(sorted(members))
        r["split"] = "test" if members & TEST else "validation" if members & VAL else "train"
        copies = hashes[r["sha256"]]
        conflicting = len({(d["exercise"],d["clip_form"]) for d in copies}) > 1
        r["eligible"] = not conflicting and r["id"] == copies[0]["id"]
    return components


def main():
    from detector import PersonDetector
    from pose import PoseEstimator
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in
            sorted((ROOT/"data/external/fitness_batch/metadata").glob("mv_*.json"))]
    if not rows:
        raise SystemExit("Collect Mendeley clips first.")
    components = assign_splits(rows)
    with (OUT/"subject_split.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["id","local_path","sha256","subject_group","split_group","exercise","view","clip_form","split","eligible"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    samples = [r for r in rows if r["split"] != "test" and r["eligible"]]
    detector, pose = PersonDetector(), PoseEstimator()
    for i,r in enumerate(samples,1):
        r["features"] = summarize_clip(ROOT/r["local_path"], detector, pose)
        if i % 10 == 0:
            print(f"Sampled {i}/{len(samples)} development clips", flush=True)
    scores = {}
    for ex in sorted({r["exercise"] for r in rows}):
        groups = [[r for r in samples if r["exercise"] == ex and r["split"] == sp and r["features"] is not None]
                  for sp in ("train","validation")]
        train, val = groups
        metrics = dict(train_used=len(train), validation_used=len(val), rejected=sum(r["exercise"]==ex
                       and r["features"] is None for r in samples))
        if all(len({r["clip_form"] for r in group}) == 2 for group in groups):
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=.1, class_weight="balanced", random_state=42))
            model.fit([r["features"] for r in train],[r["clip_form"] for r in train])
            truth = [r["clip_form"] for r in val]
            pred = model.predict([r["features"] for r in val])
            metrics.update(balanced_accuracy=round(balanced_accuracy_score(truth, pred),4),
                           confusion_bad_good=confusion_matrix(truth,pred,labels=["bad","good"]).tolist())
        scores[ex] = metrics
    with (OUT/"pilot_features.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id","split","status"]+[f"{j}_p{q}" for j in ("elbow","shoulder","hip","knee") for q in (10,50,90)])
        for r in samples:
            v = r["features"]
            w.writerow([r["id"],r["split"],"usable" if v is not None else "insufficient_pose"]+
                       ([round(float(x),3) if np.isfinite(x) else "" for x in v] if v is not None else [""]*12))
    report = dict(task="clip-level good/bad", test_evaluated=False, report_split="validation",
                  merged_subjects=[sorted(g) for g in components.values() if len(g)>1],
                  excluded_duplicates=sum(not r["eligible"] for r in rows), metrics=scores)
    (OUT/"pilot_validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
