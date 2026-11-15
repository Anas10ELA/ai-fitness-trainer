"""Offline phase baseline: v1 training, v2 separate-source validation only.

Run with python -m scripts.phase_pilot. Never writes production checkpoints.
"""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

from scripts.phase_review import ANNOTATIONS, OUT, ROOT, TARGETS, build_excerpt, source
from scripts.train_dl_v4 import BASE_NAMES, build_base_matrix

LAGS_SECONDS = (0.2, 0.1, 0.0)
REGULARIZATION_C = 0.3
DEST = OUT / "phase_pilot"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def temporal_features(base, seconds, lags=LAGS_SECONDS):
    """Past-only samples at fixed elapsed lags, left-padded within ONE clip."""
    base, seconds = np.asarray(base), np.asarray(seconds, dtype=float)
    lag = np.asarray(lags, dtype=float)
    if (base.ndim != 2 or len(base) == 0 or seconds.shape != (len(base),)
            or not np.isfinite(base).all() or not np.isfinite(seconds).all()
            or np.any(np.diff(seconds) <= 0) or lag.ndim != 1 or not len(lag)
            or not np.isfinite(lag).all() or np.any(lag < 0)):
        raise ValueError("Features need finite, increasing timestamps and nonnegative lags")
    indices = np.searchsorted(seconds, seconds[:, None] - lag + 1e-9, side="right") - 1
    indices = np.minimum(np.maximum(indices, 0), np.arange(len(base))[:, None])
    return base[indices].reshape(len(base), -1)


def source_weights(lengths):
    """Equal total weight per source, while keeping mean frame weight at one."""
    if not lengths or any(n <= 0 for n in lengths):
        raise ValueError("Empty training source")
    total = sum(lengths)
    return np.concatenate([np.full(n, total / (len(lengths) * n)) for n in lengths])


def assert_disjoint(train, validation):
    for field in ("source_group", "raw_sha256", "source_fingerprint", "split_group"):
        left = {c[field] for c in train}
        right = {c[field] for c in validation}
        if left & right:
            raise ValueError(f"Train/validation overlap in {field}: {sorted(left & right)}")
    for split in (train, validation):
        if len({c["raw_sha256"] for c in split}) != len(split):
            raise ValueError("Repeated source within a split")


def score_states(truth, predicted, n_classes):
    matrix = confusion_matrix(truth, predicted, labels=np.arange(n_classes))
    support = matrix.sum(axis=1)
    present = support > 0
    recalls = np.divide(matrix.diagonal(), support, out=np.zeros(n_classes), where=present)
    return dict(accuracy=float(np.trace(matrix) / matrix.sum()),
                balanced_accuracy_present_states=float(recalls[present].mean()),
                recall=[float(r) if p else None for r, p in zip(recalls, present)],
                support=support.tolist(), confusion_true_by_predicted=matrix.tolist())


def load_batches():
    with (ANNOTATIONS / "phase_screening_v1.csv").open(encoding="utf-8-sig") as stream:
        screening = {r["path"]: r for r in csv.DictReader(stream)}
    batches = {}
    for batch, split in (("v1", "train"), ("v2", "validation")):
        manifest = ANNOTATIONS / f"phase_seed_{batch}.json"
        records = json.loads(manifest.read_text(encoding="utf-8"))["excerpts"]
        clips = []
        for r in records:
            clip_id, data = build_excerpt(r)  # Rechecks source hashes and contiguous tracks.
            video, _ = source(r["exercise"], r["video"], r["origin"])
            raw_hash = sha256(video)
            screened = screening.get(video.relative_to(ROOT).as_posix(), {})
            if screened and (screened["sha256"] != raw_hash or screened["screen"] == "exclude"):
                raise ValueError(f"Screening changed or source excluded: {video}")
            fps = float(data.get("nominal_fps", 0))
            if not np.isfinite(fps) or fps <= 0:
                cap = cv2.VideoCapture(str(video))
                try:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                finally:
                    cap.release()
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Cannot determine recording FPS: {video}")
            seconds = np.asarray(data.get("decoder_seconds", []), dtype=float)
            if bool(data.get("decoder_clock_valid", False)):
                if (seconds.shape != data["frame_states"].shape
                        or not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0)):
                    raise ValueError(f"Invalid declared decoder clock: {video}")
                clock = "decoder_seconds"
            else:
                seconds = data["frame_ids"] / fps
                clock = "source_frame_over_nominal_fps"
            seconds = seconds - seconds[0]
            features = temporal_features(build_base_matrix(data["keypoints"]), seconds)
            clips.append(dict(
                exercise=r["exercise"], clip_id=clip_id, split=split,
                source_group=data["source_group"], raw_sha256=raw_hash,
                source_fingerprint=data["source_fingerprint"],
                split_group=screened.get("group_hint") or data["source_group"],
                annotation_sha256=sha256(manifest), frames=len(features),
                complete_reps=len(data["rep_starts"]), nominal_fps=fps, clock=clock,
                variant=r.get("variant", "not_separately_categorized"),
                state_names=data["state_names"].tolist(), features=features,
                states=data["frame_states"], frame_ids=data["frame_ids"], seconds=seconds))
        batches[split] = clips
    assert_disjoint(batches["train"], batches["validation"])
    return batches


def predict_archive(path, features):
    """Small numeric-only export for reproducible offline inference, not DLEngine."""
    with np.load(path, allow_pickle=False) as d:
        logits = ((features - d["scaler_mean"]) / d["scaler_scale"]) @ d["coef"].T + d["intercept"]
        indices = (logits[:, 0] > 0).astype(int) if logits.shape[1] == 1 else logits.argmax(axis=1)
        return d["classes"][indices]


def fit_exercise(exercise, train, validation, out):
    names = train[0]["state_names"]
    if any(c["state_names"] != names for c in train + validation):
        raise ValueError("Inconsistent phase vocabulary")
    x = np.concatenate([c["features"] for c in train])
    y = np.concatenate([c["states"] for c in train])
    if set(y) != set(range(len(names))):
        raise ValueError(f"Training set missing states for {exercise}")
    weights = source_weights([c["frames"] for c in train])
    scaler = StandardScaler().fit(x, sample_weight=weights)
    model = LogisticRegression(C=REGULARIZATION_C, solver="lbfgs", max_iter=2000,
                               tol=1e-5, random_state=42)
    model.fit(scaler.transform(x), y, sample_weight=weights)
    if model.n_iter_.max() >= model.max_iter:
        raise RuntimeError(f"Baseline did not converge: {exercise}")
    majority = int(np.bincount(y, weights=weights, minlength=len(names)).argmax())
    path = out / f"{exercise}.npz"
    np.savez_compressed(path, version="offline_phase_pilot_v1", production_ready=False,
                        coef=model.coef_, intercept=model.intercept_, classes=model.classes_,
                        scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, state_names=names,
                        lags_seconds=LAGS_SECONDS, base_names=BASE_NAMES, C=REGULARIZATION_C)
    reports, truths, predictions, baselines, frame_rows = [], [], [], [], []
    for clip in validation:
        truth = clip["states"]
        pred = model.predict(scaler.transform(clip["features"]))
        if not np.array_equal(pred, predict_archive(path, clip["features"])):
            raise AssertionError("Exported model prediction mismatch")
        baseline = np.full(len(truth), majority)
        reports.append(dict(clip_id=clip["clip_id"], variant=clip["variant"], frames=len(truth),
                            model=score_states(truth, pred, len(names)),
                            majority_baseline=score_states(truth, baseline, len(names))))
        truths.append(truth)
        predictions.append(pred)
        baselines.append(baseline)
        frame_rows.extend([clip["clip_id"], int(frame), float(t), names[a], names[b], names[majority]]
                          for frame, t, a, b in zip(clip["frame_ids"], clip["seconds"], truth, pred))
    with (out / f"{exercise}_validation_frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "source_frame", "elapsed_seconds", "true_state", "predicted_state", "baseline_state"])
        writer.writerows(frame_rows)
    pooled = np.concatenate(truths)
    return dict(
        state_names=names, train_sources=len(train), validation_sources=len(validation),
        train_frames=len(y), validation_frames=len(pooled), majority_state=names[majority],
        train_support=np.bincount(y, minlength=len(names)).tolist(),
        model_sha256=sha256(path), solver_iterations=model.n_iter_.tolist(), clips=reports,
        model=score_states(pooled, np.concatenate(predictions), len(names)),
        majority_baseline=score_states(pooled, np.concatenate(baselines), len(names)),
        mean_clip_balanced_accuracy=float(np.mean([r["model"]["balanced_accuracy_present_states"] for r in reports])),
        mean_clip_baseline_balanced_accuracy=float(np.mean([r["majority_baseline"]["balanced_accuracy_present_states"] for r in reports])))


def main():
    batches = load_batches()
    DEST.mkdir(parents=True, exist_ok=True)
    omitted = {"features", "states", "frame_ids", "seconds"}
    snapshot = [{k: v for k, v in c.items() if k not in omitted} for split in batches.values() for c in split]
    (DEST / "split_manifest.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    report = dict(
        task="frame_phase_classification", status="experimental_not_for_live_use",
        train_batch="v1", validation_batch="v2", untouched_test_evaluated=False,
        participant_disjoint_verified=False, independent_human_labels=False,
        selection="Manually selected excerpts, not random or representative of full workouts",
        split_checks=["source identity", "exact raw hash", "source fingerprint", "known duplicate group"],
        parameters=dict(C=REGULARIZATION_C, lags_seconds=LAGS_SECONDS, solver="lbfgs",
                        weighting="equal total per source, no form rating or class weights",
                        scaler="fit on training only with source weights", tuning_on_v2=False),
        sklearn_version=sklearn.__version__, numpy_version=np.__version__,
        code_sha256=sha256(Path(__file__)), feature_code_sha256=sha256(ROOT / "scripts/train_dl_v4.py"),
        limitations=["Assistant visual labels, not independent coach ground truth",
                     "Source-disjoint only; shared people and re-encoded copies may remain",
                     "Pose confidence is not used by the existing ten-feature baseline",
                     "Recorded playback time is not physiological time under tension",
                     "No repetition counting or form-quality accuracy is evaluated",
                     "Two validation clips per exercise except high_knees (four)",
                     "Burpee validation includes a knee-supported push-up variant"], metrics={})
    for ex in TARGETS:
        train = [c for c in batches["train"] if c["exercise"] == ex]
        validation = [c for c in batches["validation"] if c["exercise"] == ex]
        metric = fit_exercise(ex, train, validation, DEST)
        report["metrics"][ex] = metric
        print(f"{ex}: source-mean balanced accuracy {metric['mean_clip_balanced_accuracy']:.3f}; "
              f"majority {metric['mean_clip_baseline_balanced_accuracy']:.3f}", flush=True)
    (DEST / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(DEST / "validation.json", flush=True)


if __name__ == "__main__":
    main()
