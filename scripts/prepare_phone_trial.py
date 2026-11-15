"""Prepare a local phone-video trial without modifying its original or model."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.audit_exercise_collection import sha256


def prepare(source, destination, checkpoint, *, clockwise=False):
    source, destination, checkpoint = map(Path, (source, destination, checkpoint))
    outputs = [destination, destination.with_suffix('.json'), destination.with_suffix('.npz')]
    if destination.suffix.lower() != '.mp4' or any(p.exists() for p in outputs):
        raise ValueError('Choose new MP4, JSON and NPZ output paths')
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    writer = None
    raw_times, effective_times, source_indices, target_times = [], [], [], []
    previous, previous_index, tick = None, None, 0
    fps = 15.
    declared_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    nominal_fps = cap.get(cv2.CAP_PROP_FPS)
    orientation = cap.get(cv2.CAP_PROP_ORIENTATION_META)
    corrected_first = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            raw_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.
            now = raw_time
            index = len(raw_times)
            if index == 0 and -.25 <= now < 0:
                now = 0.
                corrected_first = True
            if (not np.isfinite(now) or now < 0 or
                    (effective_times and (now <= effective_times[-1] or now-effective_times[-1] > .25))):
                raise ValueError('Decoder clock has an unsupported discontinuity')
            if index == 0 and now > 1e-9:
                raise ValueError('Unsupported positive clock offset; first sample must start at zero')
            raw_times.append(raw_time)
            effective_times.append(now)
            if clockwise:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            h, w = frame.shape[:2]
            scale = min(1., 960 / max(h, w))
            size = (2 * round(w * scale / 2), 2 * round(h * scale / 2))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            if writer is None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
                if not writer.isOpened():
                    raise OSError('MP4 encoder unavailable')
            # Zero-order hold: each output uses only an already decoded past frame.
            while previous is not None and tick/fps < now - 1e-9:
                writer.write(previous)
                target_times.append(tick/fps)
                source_indices.append(previous_index)
                tick += 1
            previous, previous_index = frame, index
        if previous is None:
            raise ValueError('No decodable video frames')
        while tick/fps <= effective_times[-1] + 1e-9:
            writer.write(previous)
            target_times.append(tick/fps)
            source_indices.append(previous_index)
            tick += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    np.savez_compressed(outputs[2], raw_decoder_seconds=raw_times, effective_seconds=effective_times,
                        source_rows=source_indices, grid_seconds=target_times)
    report = dict(source_sha256=sha256(source), model_sha256_before_prediction=sha256(checkpoint),
                  output_sha256=sha256(destination), source_declared_frames=declared_frames,
                  decoded_frames=len(raw_times), frame_count_discrepancy=declared_frames-len(raw_times),
                  source_nominal_fps=nominal_fps, source_orientation_metadata=orientation,
                  rotation='clockwise_90' if clockwise else 'none',
                  negative_first_decoder_timestamp_replaced_with_zero=corrected_first,
                  clock='opencv_decoder_clock_with_explicit_first_timestamp_repair_not_verified_pts',
                  output_fps=fps, output_frames=tick, dimensions=size, audio_preserved=False,
                  resampling='past_frame_hold_no_interpolation',
                  status='new_user_trial_not_training_data_not_human_ground_truth')
    outputs[1].write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('destination')
    parser.add_argument('--checkpoint', default='results/pullup_phase_v1/model.pt')
    parser.add_argument('--clockwise', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination, args.checkpoint, clockwise=args.clockwise), indent=2))
