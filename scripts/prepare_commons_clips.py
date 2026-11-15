"""Prepare visually inspected exercise intervals; retain shared source identity."""
import hashlib
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/external/fitness_batch"


def main():
    parent = BATCH/"metadata/commons_64089609.json"
    metadata = json.loads(parent.read_text(encoding="utf-8"))
    source = ROOT/metadata["local_path"]
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(3)), int(cap.get(4))
    try:
        for name, start, end, view in [("front_a",0,3.2,"front"), ("front_b",10.4,13.2,"front"),("side_a",22.6,25.5,"side")]:
            clip_id = "commons_64089609_" + name
            dest = source.with_name(clip_id + ".mp4")
            first, stop = round(start*fps), round(end*fps)
            if not dest.exists():
                cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                writer = cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
                if not writer.isOpened():
                    raise RuntimeError("Cannot encode exercise interval")
                try:
                    for _ in range(first,stop):
                        ok,frame=cap.read()
                        if not ok:
                            raise RuntimeError("Source interval truncated")
                        writer.write(frame)
                finally:
                    writer.release()
            item = {**metadata, "id":clip_id, "local_path":dest.relative_to(ROOT).as_posix(),
                    "parent_id":metadata["id"], "subject_group":"commons:64089609", "view":view,
                    "variant":"jumping jacks", "review":"pending_phase_labels",
                    "sha256":hashlib.sha256(dest.read_bytes()).hexdigest(),
                    "source_frame_start":first, "source_frame_end_exclusive":stop,
                    "modifications":"Visually selected temporal crop, re-encoded MP4, no audio. Same source and performer; never split apart."}
            for k in ("size","extension","byte_offset","packed","crc","archive_member"):
                item.pop(k,None)
            (BATCH/"metadata"/(clip_id+".json")).write_text(json.dumps(item,indent=2),encoding="utf-8")
    finally:
        cap.release()
    metadata["review"] = "needs_segmentation"
    parent.write_text(json.dumps(metadata,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
