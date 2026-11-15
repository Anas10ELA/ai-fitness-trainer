"""Stage-1 CLI for existing pixel-coordinate pose NPZ files; no form scoring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from offline_analysis.normalization import normalize_spatial, resample_series


def load_pose_input(path, *, cfr_fps=None, cut_rows=(), max_segment_gap=.25):
    with np.load(path, allow_pickle=False) as saved:
        points, scores = saved['keypoints'], saved['scores']
        frame_ids = saved['frame_ids']
        if (frame_ids.shape != (len(points),) or frame_ids.dtype.kind not in 'iu'
                or np.any(frame_ids < 0) or np.any(np.diff(frame_ids.astype(float)) <= 0)):
            raise ValueError('Invalid source frame IDs')
        if cfr_fps is not None:
            if not np.isfinite(cfr_fps) or cfr_fps <= 0:
                raise ValueError('CFR assumption requires a positive FPS')
            seconds = frame_ids.astype(float) / cfr_fps
            timing = 'estimated_from_explicit_cfr_assumption'
        elif bool(saved.get('decoder_clock_valid', False)) and 'decoder_seconds' in saved:
            seconds = saved['decoder_seconds'].astype(float)
            timing = 'opencv_decoder_clock_monotonic_not_pts_verified'
        else:
            raise ValueError('Missing trusted clock. Supply --assume-cfr-fps only for a known CFR source; do not guess VFR timing.')
        tracks = saved.get('track_ids', np.zeros(len(points), dtype=np.int64))
    if tracks.shape != (len(points),) or tracks.dtype.kind not in 'iu' or np.any(tracks < 0):
        raise ValueError('Invalid track IDs')
    if seconds.shape != (len(points),) or not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0):
        raise ValueError('Source clock must be finite and strictly increasing')
    if not len(points) or not np.isfinite(max_segment_gap) or max_segment_gap <= 0:
        raise ValueError('Empty pose or invalid gap limit')
    boundaries = np.r_[True, (tracks[1:] != tracks[:-1]) | (np.diff(seconds) > max_segment_gap)]
    for row in cut_rows:
        if not isinstance(row, (int, np.integer)) or not 0 <= row < len(points):
            raise ValueError('Cut rows must be source pose-row indices inside this file')
        boundaries[row] = True
    return points, scores, seconds, np.cumsum(boundaries) - 1, frame_ids, timing


def prepare(input_path, output_path, *, target_hz=30., cfr_fps=None, cut_rows=()):
    input_path, output_path = Path(input_path), Path(output_path)
    report_path = output_path.with_suffix('.json')
    if output_path.suffix.lower() != '.npz':
        raise ValueError('Output must end in .npz')
    if output_path.exists() or report_path.exists():
        raise FileExistsError('Choose a new output path; originals and previous runs are never overwritten')
    points, scores, seconds, segments, frame_ids, timing = load_pose_input(
        input_path, cfr_fps=cfr_fps, cut_rows=cut_rows)
    spatial = normalize_spatial(points, scores, seconds, segments)
    temporal = resample_series(seconds, np.concatenate([spatial.body_xy, spatial.trajectory_xy], axis=2),
                               spatial.confidence, segments, target_hz=target_hz)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, version='offline_normalization_v1', units='torso_lengths',
        source_seconds=seconds, source_frame_ids=frame_ids, source_segments=spatial.segments,
        source_body_xy=spatial.body_xy, source_trajectory_xy=spatial.trajectory_xy,
        source_confidence=spatial.confidence, source_hip_center_px=spatial.hip_center_px,
        source_origin_px=spatial.origin_px, source_scale_px=spatial.scale_px,
        grid_seconds=temporal.seconds, grid_segments=temporal.segments,
        grid_body_xy=temporal.values[:, :, :2], grid_trajectory_xy=temporal.values[:, :, 2:],
        grid_confidence=temporal.confidence, observed=temporal.observed,
        filtered=temporal.filtered, filter_edge=temporal.filter_edge,
        left_source_row=temporal.left_source_row, right_source_row=temporal.right_source_row,
        timing_status=timing, reference_approved=False)
    report = dict(stage='normalization_only_not_reference_comparison',
        input=str(input_path.resolve()), input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
        implementation_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
                                            'offline_analysis/normalization.py').read_bytes()).hexdigest(),
        input_rows=len(points), output_rows=len(temporal.seconds), target_hz=target_hz,
        segments=int(spatial.segments.max()) + 1, timing_status=timing,
        source_joint_sample_coverage=float((spatial.confidence > 0).mean()),
        grid_joint_sample_coverage=float((temporal.confidence > 0).mean()),
        invalid_scale_segments=[int(s) for s in np.unique(spatial.segments)
                                if not np.isfinite(spatial.scale_px[spatial.segments == s]).any()],
        filtered_joint_samples=int(temporal.filtered.sum()), filter_edge_joint_samples=int(temporal.filter_edge.sum()),
        limitations=['No camera stabilization, viewpoint correction, shot-cut detection or identity certification',
                     'Both hips and a reliable torso calibration are required; occlusion causes abstention',
                     'COCO-17 pixel coordinates only; no implicit MediaPipe-33 conversion',
                     'No new form score, certified reference, rep count, TUT estimate, video or audio'])
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--target-hz', type=float, default=30.)
    p.add_argument('--assume-cfr-fps', type=float)
    p.add_argument('--cut-row', type=int, action='append', default=[])
    args = p.parse_args()
    print(json.dumps(prepare(args.input, args.output, target_hz=args.target_hz,
                             cfr_fps=args.assume_cfr_fps, cut_rows=args.cut_row), indent=2))


if __name__ == '__main__':
    main()
