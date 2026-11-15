"""Create traceable, uncropped contact sheets from a user-supplied local video."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def screen(video, output, *, start=0., stop=None, step=5.):
    video, output = Path(video).resolve(), Path(output)
    cap = cv2.VideoCapture(str(video))
    try:
        fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0 or frames <= 0:
            raise ValueError('Unreadable video')
        duration = frames/fps
        stop = duration if stop is None else stop
        if not np.isfinite([start, stop, step]).all() or not 0 <= start < stop <= duration+.001 or step <= 0:
            raise ValueError('Invalid screening interval')
        if (stop-start)/step > 600:
            raise ValueError('Use a shorter interval or wider sampling step (max 600 samples)')
        times = np.arange(start, stop, step)
        output.mkdir(parents=True, exist_ok=False)
        records = []
        for page in range(0, len(times), 12):
            group = times[page:page+12]
            canvas = np.full(((len(group)+3)//4*255, 4*400, 3), 24, np.uint8)
            for i, requested in enumerate(group):
                frame_id = min(frames-1, int(round(requested*fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Frame could not be decoded: {frame_id}')
                decoded_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))-1
                seconds = float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000
                h, w = frame.shape[:2]
                scale = min(400/w, 225/h)
                small = cv2.resize(frame, (round(w*scale), round(h*scale)))
                y, x = i//4*255, i%4*400
                canvas[y:y+small.shape[0], x:x+small.shape[1]] = small
                cv2.putText(canvas, f'{seconds:07.3f}s | frame {decoded_id}', (x+8, y+246),
                            cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1, cv2.LINE_AA)
                records.append(dict(requested_seconds=float(requested), frame_id=decoded_id,
                                    decoder_seconds=seconds, sheet=f'sheet_{page//12:02d}.jpg', tile=i))
            if not cv2.imwrite(str(output/f'sheet_{page//12:02d}.jpg'), canvas):
                raise OSError('Could not write sheet')
        h = hashlib.sha256()
        with video.open('rb') as stream:
            for block in iter(lambda: stream.read(1024**2), b''):
                h.update(block)
        data = dict(source=str(video), source_sha256=h.hexdigest(), nominal_fps=fps,
                    frame_count=frames, estimated_duration_sec=duration,
                    clock='OpenCV decoder seconds; frame targeting uses nominal FPS; not independently PTS verified',
                    labels_created=False, samples=records)
        (output/'manifest.json').write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
        return dict(output=str(output.resolve()), samples=len(records), source_sha256=h.hexdigest())
    finally:
        cap.release()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--stop', type=float)
    p.add_argument('--step', type=float, default=5)
    args = p.parse_args()
    print(json.dumps(screen(args.video, args.output, start=args.start, stop=args.stop, step=args.step)))
