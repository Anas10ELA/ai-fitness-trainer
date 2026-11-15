"""Offline DTW design experiment, not a form classifier. Requires NumPy only."""

from pathlib import Path

import numpy as np


def sample_knee():
    root = Path(__file__).resolve().parents[2] / "data"
    name = "squat/sq1_label_ready.npz"
    with np.load(root / "labeled_v2" / name) as labels:
        start = int(labels["rep_starts"][0])
        end = int(labels["rep_ends"][0]) + 1
    with np.load(root / "processed" / name) as pose:
        points = pose["keypoints"][start:end].astype(float)
        scores = pose["scores"][start:end]
        if not np.all(np.diff(pose["frame_ids"][start:end]) == 1):
            raise ValueError("This controlled example needs consecutive source frames.")
    hip, knee, ankle = (points[:, j] for j in (12, 14, 16))
    if np.any(scores[:, [12, 14, 16]] < 0.3) or np.any(
        np.all(points[:, [12, 14, 16]] == 0, axis=-1)
    ):
        raise ValueError("Right leg not visible throughout this example.")
    u, v = hip - knee, ankle - knee
    if np.any(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) < 1e-6):
        raise ValueError("Degenerate joint angle.")
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    return np.degrees(np.arctan2(np.abs(cross), np.sum(u * v, axis=1)))


def aligned_mae(user, ref, band=0.15):
    """Exact DTW in a relative-time band; report one error per user sample."""
    n, m = len(user), len(ref)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    parent = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if abs((i - 1) / (n - 1) - (j - 1) / (m - 1)) > band:
                continue
            prev = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=acc.__getitem__)
            if np.isfinite(acc[prev]):
                acc[i, j] = abs(user[i - 1] - ref[j - 1]) + acc[prev]
                parent[i, j] = prev
    if (n, m) not in parent:
        raise ValueError("No feasible alignment.")
    matched = [[] for _ in user]
    i, j = n, m
    while i and j:
        matched[i - 1].append(ref[j - 1])
        i, j = parent[i, j]
    return np.mean(np.abs(user - [np.median(row) for row in matched]))


if __name__ == "__main__":
    ref = sample_knee()
    # Controlled changes to an angle signal, not new videos or clinical labels.
    slow = np.repeat(ref, 2)
    shallow = ref + 15 * (ref.max() - ref) / np.ptp(ref)
    for label, curve in [("baseline", ref), ("2x duration", slow), ("shallower", shallow)]:
        error = aligned_mae(curve, ref)
        bottom = curve.min() - ref.min()
        print(f"{label:12} samples={len(curve):3d}  MAE={error:.2f} deg  "
              f"bottom delta={bottom:+.2f} deg")
