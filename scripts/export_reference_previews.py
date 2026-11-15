"""Export silent, frame-bounded local review previews, never training examples."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import cv2

from scripts.review_uploaded_video import transcode
from scripts.validate_reference_screening import ROOT, validate


def export(recipe, output, segment_ids, *, root=ROOT):
    recipe, output = Path(recipe), Path(output)
    validation = validate(recipe, root=root, verify_source=True)
    data = json.loads(recipe.read_text(encoding='utf-8'))
    segments = {segment['id']: segment for segment in data['segments']}
    if (not segment_ids or len(set(segment_ids)) != len(segment_ids)
            or any(not re.fullmatch(r'[a-zA-Z0-9_-]+', key) or key not in segments for key in segment_ids)):
        raise ValueError('Select unique, known segment identifiers')
    output.mkdir(parents=True, exist_ok=False)
    clips = []
    for key in segment_ids:
        segment = segments[key]
        start, end = segment['frames']
        destination = output/f'{key}.mp4'
        # Decode and trim by source frame index; do not approximate boundaries using seek time.
        filters = (f'trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,'
                   'scale=960:960:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1')
        transcode(['-i', data['source_path'], '-map', '0:v:0', '-an', '-sn', '-dn',
                   '-vf', filters, '-fps_mode', 'passthrough', '-c:v', 'libx264',
                   '-preset', 'fast', '-crf', '22', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(destination)])
        cap = cv2.VideoCapture(str(destination))
        try:
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, _ = cap.read()
            if not ok or frames != end-start:
                raise ValueError(f'Preview frame count mismatch: {key}')
        finally:
            cap.release()
        clips.append(dict(segment_id=key, file=destination.name, source_frames=[start, end],
                          frame_count=frames, proposed_form_label=segment['proposed_form_label'],
                          sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))
    manifest = dict(version='reference_review_previews_v1', purpose='local_human_review_only',
                    source_sha256=data['source_sha256'], source_group=data['source_group'],
                    recipe=str(recipe.resolve()), recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
                    frame_convention=data['frame_convention'], audio_included=False,
                    training_eligible=False, coach_approved=False, validation=validation, clips=clips)
    (output/'screening_snapshot.json').write_bytes(recipe.read_bytes())
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
    return dict(output=str(output.resolve()), previews=len(clips), training_eligible=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--segment', action='append', required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.recipe, args.output, args.segment), indent=2))
