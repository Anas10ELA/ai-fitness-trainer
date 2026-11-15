"""Inspect source RGB at pose-row indices and export explicitly reviewed excerpts."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts.label_tool_v2 import EXERCISE_CONFIG

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase_review"
TARGETS = ("high_knees", "mountain_climber", "burpee")
ANNOTATIONS = ROOT/"data/annotations"


def source(ex, stem, origin="legacy"):
    if ex not in EXERCISE_CONFIG or not stem or Path(stem).name != stem:
        raise ValueError("Unknown exercise or invalid video ID")
    base = {"legacy": ROOT/"data", "external": ROOT/"data/external/fitness_batch"}[origin]
    videos = [p for p in (base/"raw"/ex).glob(stem + ".*")
              if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"}]
    if len(videos) != 1:
        raise ValueError(f"Expected one source video for {ex}/{stem}, found {len(videos)}")
    return (videos[0], base/"processed"/ex/(stem + ".npz"))


def make_sheet(ex, stem, start, stop, step, origin, raw=False):
    video, pose = source(ex, stem, origin)
    cap = cv2.VideoCapture(str(video))
    try:
        if raw:
            ids = np.arange(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        else:
            with np.load(pose, allow_pickle=False) as data:
                points, ids, scores = [data[k] for k in ("keypoints","frame_ids","scores")]
        rows = list(range(start, min(len(ids), stop), step))
        if not rows or start < 0:
            raise ValueError("No frames in requested interval")
        for page in range(0, len(rows), 80):
            group = rows[page:page+80]
            canvas = np.zeros(((len(group)+7)//8*111, 8*130, 3), np.uint8)
            for n, k in enumerate(group):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(ids[k]))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode {video}:{ids[k]}")
                h, w = frame.shape[:2]
                xy = [] if raw else points[k][(scores[k] > .30) & (points[k] != 0).any(1)]
                if len(xy) > 6:
                    lo, hi = xy.min(0), xy.max(0)
                    pad = max(8, .22*max(hi-lo))
                    x,y = np.maximum(0,lo-pad).astype(int)
                    X,Y = np.minimum((w,h),hi+pad).astype(int)
                    if X > x and Y > y:
                        frame = frame[y:Y,x:X]
                h,w = frame.shape[:2]
                s = min(130/w,92/h)
                small = cv2.resize(frame,(max(1,round(w*s)),max(1,round(h*s))))
                y,x = n//8*111, n%8*130
                canvas[y:y+small.shape[0],x:x+small.shape[1]] = small
                cv2.putText(canvas,str(k), (x+4,y+106),0,.45,(0,230,255),1,cv2.LINE_AA)
            dest = OUT/("raw_sheets" if raw else "sheets")/ex/f"{stem}_{group[0]}_{group[-1]}_s{step}.jpg"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not cv2.imwrite(str(dest),canvas):
                raise OSError(dest)
            print(dest)
    finally:
        cap.release()


def local_queue():
    with (ROOT/"results/data_collection/annotation_queue.csv").open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["exercise"] in TARGETS]


def overview():
    for ex in TARGETS:
        rows = sorted((r for r in local_queue() if r["exercise"] == ex), key=lambda r: r["path"])
        for ix in range(0,len(rows),8):
            group = rows[ix:ix+8]
            img = np.zeros((len(group)*105,8*140,3),np.uint8)
            for n,r in enumerate(group):
                path = ROOT/r["path"]
                cap = cv2.VideoCapture(str(path))
                try:
                    size = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    for col, fraction in enumerate(np.linspace(.04,.96,8)):
                        cap.set(cv2.CAP_PROP_POS_FRAMES,int(size*fraction))
                        ok,frame=cap.read()
                        if ok:
                            h,w = frame.shape[:2]
                            s = min(140/w,83/h)
                            f = cv2.resize(frame,(max(1,round(w*s)),max(1,round(h*s))))
                            y,x=n*105,col*140
                            img[y:y+f.shape[0],x:x+f.shape[1]]=f
                finally:
                    cap.release()
                cv2.putText(img,path.stem,(5,n*105+100),0,.45,(0,230,255),1,cv2.LINE_AA)
            dest=OUT/"screening"/f"{ex}_{ix:02d}.jpg"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not cv2.imwrite(str(dest),img):
                raise OSError(dest)


def phase_labels(record):
    """All positions in the recipe are inclusive, zero-based source pose rows."""
    ex = record["exercise"]
    lo, hi = record["rows"]
    names = np.array([s[0] for s in EXERCISE_CONFIG[ex]["states"]])
    if ex in ("squat", "pullup", "pushup") and "runs" in record:
        # Some recordings begin/end mid-rep. Keep their observed phases without
        # manufacturing starts or completions just to fit the cycle template.
        runs = record["runs"]
        if (lo < 0 or hi < lo or not runs or runs[0][0] != lo or runs[-1][0] > hi or
                any(a[0] >= b[0] for a,b in zip(runs,runs[1:])) or
                any(s not in range(len(names)) for _,s in runs)):
            raise ValueError("Invalid phase intervals")
        states = np.empty(hi-lo+1,np.int32)
        for (a,s),(b,_) in zip(runs,runs[1:]+[[hi+1,0]]):
            states[a-lo:b-lo] = s
        reps = np.asarray(record["complete_reps"],np.int32).reshape(-1,2)
        if (np.any(reps[:,0] < lo) or np.any(reps[:,1] > hi) or
                np.any(reps[:,0] >= reps[:,1]) or np.any(reps[1:,0] <= reps[:-1,1])):
            raise ValueError("Invalid complete reps")
        for a,b in reps:
            seq = states[a-lo:b-lo+1]
            if (a == lo or states[a-lo-1] != 0 or states[b-lo-1] != 3 or
                    seq[np.r_[True,np.diff(seq)!=0]].tolist() != [1,2,3,0]):
                raise ValueError("A complete rep must return to its rest phase")
        return names,states,reps[:,0]-lo,reps[:,1]-lo
    if ex not in TARGETS or lo < 0 or hi < lo:
        raise ValueError("Invalid excerpt")
    # Each cycle lists the first row of each non-base phase, then its final row.
    states = np.zeros(hi-lo+1, dtype=np.int32)
    starts, ends = [], []
    last = lo - 1
    for cycle in record["cycles"]:
        if (len(cycle) != len(names) or cycle[0] <= last or cycle[-1] > hi
                or any(a >= b for a, b in zip(cycle[:-2], cycle[1:-1]))
                or cycle[-2] > cycle[-1]):
            raise ValueError(f"Invalid or overlapping phase boundaries: {cycle}")
        for state, (a,b) in enumerate(zip(cycle[:-1],cycle[1:]),1):
            states[a-lo:b-lo] = state
        # For a burpee the terminal row is the first upright recovery after landing.
        states[cycle[-1]-lo] = 0 if ex == "burpee" else len(names)-1
        starts.append(cycle[0]-lo)
        ends.append(cycle[-1]-lo)
        last = cycle[-1]
    for a,b in record.get("standing_holds",[]):
        if ex != "burpee" or not any(c[2] < a <= b < c[3] for c in record["cycles"]):
            raise ValueError("Standing pause must lie between the rise and the jump")
        states[a-lo:b-lo+1] = 0
    return names, states, np.asarray(starts,np.int32), np.asarray(ends,np.int32)


def build_excerpt(r):
    video, path = source(r["exercise"],r["video"],r["origin"])
    fingerprint = hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest()
                                         for p in (video,path))).hexdigest()
    if fingerprint != r["fingerprint"]:
        raise ValueError(f"Source changed since visual review: {video}")
    if "supersedes_label_sha256" in r:
        old = ROOT/"data/labeled_v2"/r["exercise"]/(r["video"]+".npz")
        if hashlib.sha256(old.read_bytes()).hexdigest() != r["supersedes_label_sha256"]:
            raise ValueError(f"Existing labels changed since review: {old}")
    names, states, starts, ends = phase_labels(r)
    lo, hi = r["rows"]
    span = slice(lo,hi+1)
    with np.load(path,allow_pickle=False) as pose:
        ids = pose["frame_ids"][span]
        if len(ids) != len(states) or np.any(np.diff(ids)!=1):
            raise ValueError(f"Incomplete source frames in {path}")
        if "track_ids" in pose and len(np.unique(pose["track_ids"][span])) != 1:
            raise ValueError(f"Track changed in {path}")
        data = {k:pose[k][span] for k in ("keypoints","scores","frame_ids","track_ids","decoder_seconds") if k in pose}
        data.update({k:pose[k] for k in ("nominal_fps","decoder_clock_valid") if k in pose})
    clip_id = f"{r['video']}__rows_{lo}_{hi}"
    data.update(exercise=r["exercise"], video_id=clip_id, source_video=r["video"],
                source_pose_row_start=lo, source_pose_row_end=hi, source_fingerprint=fingerprint,
                source_group=f"{r['origin']}/{r['exercise']}/{r['video']}", n_frames=len(states),
                state_names=names, frame_states=states, frame_state_names=names[states],
                rep_starts=starts, rep_ends=ends, rep_qualities=np.full(len(starts),-1,np.int32),
                label_origin="assistant_visual_review", coach_approved=False)
    if "variant" in r:
        data["exercise_variant"] = r["variant"]
    if "partial_edges" in r:
        data["partial_edges"] = np.asarray(r["partial_edges"],dtype=str)
        data["review_note"] = r["note"]
    if "supersedes_label_sha256" in r:
        data["supersedes_label_sha256"] = r["supersedes_label_sha256"]
    return clip_id,data


def export(batch="v1"):
    def read_seed(name):
        return json.loads((ANNOTATIONS/f"phase_seed_{name}.json").read_text(encoding="utf-8"))["excerpts"]
    earlier = read_seed("v1")
    if batch == "squat_realign":
        all_records = json.loads((ANNOTATIONS/"squat_realign_v1.json").read_text(encoding="utf-8"))["excerpts"]
        records = all_records
    else:
        all_records = earlier if batch == "v1" else earlier + read_seed("v2")
        records = all_records[len(earlier):] if batch == "v2" else all_records
    out = OUT if batch == "v1" else OUT/batch
    queue = local_queue()
    proposal_inputs = {r["path"] for r in queue}
    seen = set()
    validated = []
    for r in all_records:
        key = r["exercise"],r["origin"],r["video"]
        if key in seen:
            raise ValueError(f"Source appears twice across the selected batches: {key}")
        seen.add(key)
    for r in records:
        validated.append((r,*build_excerpt(r)))
    expected = {out/"labels"/r["exercise"]/(clip_id+".npz") for r,clip_id,_ in validated}
    stale = set((out/"labels").glob("*/*.npz")) - expected
    if stale:
        raise ValueError(f"Move superseded seed files outside the training directory: {sorted(stale)}")
    proposals = {}
    for suffix in ("","_knee_height"):
        path = ROOT/f"results/data_collection/motion_review{suffix}.csv"
        if suffix and not path.exists():
            continue
        by_video = defaultdict(list)
        with path.open(encoding="utf-8-sig") as f:
            for event in csv.DictReader(f):
                by_video[event["video"]].append(int(event["source_frame_zero_based"]))
        proposals[suffix] = by_video
    summary = defaultdict(Counter)
    events = []
    diagnostics = defaultdict(list)
    for r,clip_id,data in validated:
        ex = r["exercise"]
        dest = out/"labels"/ex/(clip_id+".npz")
        dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,**data)
        summary[ex].update(excerpts=1,frames=data["n_frames"],reps=len(data["rep_starts"]))
        for n,(s,e) in enumerate(zip(data["rep_starts"],data["rep_ends"]),1):
            events.append([ex,r["origin"],r["video"],n,int(data["frame_ids"][s]),int(data["frame_ids"][e]),"unrated"])
        if r["origin"] != "legacy" or f"data/raw/{ex}/{r['video']}.mp4" not in proposal_inputs:
            continue
        for suffix,by_video in proposals.items():
            ids = data["frame_ids"]
            hints = [i for i in by_video[f"data/raw/{ex}/{r['video']}.mp4"] if ids[0] <= i <= ids[-1]]
            hits = sum(any(ids[s] <= i <= ids[e] for i in hints)
                       for s,e in zip(data["rep_starts"],data["rep_ends"]))
            count = len(data["rep_starts"])
            diagnostics[suffix].append([ex,r["video"],count,len(hints),hits,count-hits,len(hints)-hits])
    for suffix,rows in diagnostics.items():
        with (out/f"proposal_check{suffix}.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["exercise","video","reviewed_reps","hints","reps_with_hint","missed","extra_hints"])
            w.writerows(rows)
    with (out/"reviewed_reps.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["exercise","origin","video","rep","start_source_frame","end_source_frame","form"])
        w.writerows(events)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    if batch == "squat_realign":
        # Build an opt-in merged label view. Keep original annotations and their
        # historic quality ratings intact in the canonical training directory.
        merged = out/"training_view/squat"
        merged.mkdir(parents=True,exist_ok=True)
        fixes = {r["video"]:data for r,_,data in validated}
        original = ROOT/"data/labeled_v2/squat"
        if {p.name for p in merged.glob("*.npz")} - {p.name for p in original.glob("*.npz")}:
            raise ValueError("Merged view contains unexpected label files")
        for p in sorted(original.glob("*.npz")):
            if p.stem not in fixes:
                shutil.copyfile(p,merged/p.name)
                continue
            label = {k:v for k,v in fixes[p.stem].items() if k not in ("keypoints","scores")}
            np.savez_compressed(merged/p.name,**{**label,"video_id":p.stem})
        print(json.dumps(summary))
        return
    with (ANNOTATIONS/"phase_screening_v1.csv").open(encoding="utf-8") as f:
        screening = {r["path"]:r for r in csv.DictReader(f)}
    for r in all_records:
        if r["origin"] == "legacy":
            video,pose = source(r["exercise"],r["video"])
            path = video.relative_to(ROOT).as_posix()
            if path not in {q["path"] for q in queue}:
                with np.load(pose,allow_pickle=False) as p:
                    queue.append(dict(exercise=r["exercise"],path=path,pose_frames=len(p["frame_ids"]),
                                      sha256=hashlib.sha256(video.read_bytes()).hexdigest()))
    with (out/"work_queue.csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields = ["exercise","path","screen","note","group_hint","reviewed_pose_rows","remaining_pose_rows","next_action"]
        w = csv.DictWriter(f,fields)
        w.writeheader()
        for item in queue:
            review = screening.get(item["path"])
            if review is None or review["sha256"] != item["sha256"]:
                review = dict(screen="not_screened", note="", group_hint="")
            entry = next((r for r in all_records if r["origin"]=="legacy" and r["exercise"]==item["exercise"]
                          and r["video"]==Path(item["path"]).stem),None)
            n = entry["rows"][1]-entry["rows"][0]+1 if entry else 0
            action = ("review remaining interval" if n else
                      {"candidate":"label phases", "trim":"locate continuous action", "group":"resolve source group",
                       "variant":"identify variant", "hold":"verify content before labeling",
                       "exclude":"exclude from standard exercise batch"}.get(review["screen"],"screen video"))
            w.writerow(dict(exercise=item["exercise"],path=item["path"],screen=review["screen"],note=review["note"],
                            group_hint=review["group_hint"],reviewed_pose_rows=n,
                            remaining_pose_rows=int(item["pose_frames"])-n,next_action=action))
    print(json.dumps(summary))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd",required=True)
    sub.add_parser("overview")
    sub.add_parser("export").add_argument("--batch",choices=("v1","v2","combined","squat_realign"),default="v1")
    s = sub.add_parser("sheet")
    s.add_argument("exercise", choices=tuple(EXERCISE_CONFIG))
    s.add_argument("videos", nargs="+")
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--stop", type=int, default=300)
    s.add_argument("--step", type=int, default=2)
    s.add_argument("--origin", choices=("legacy","external"), default="legacy")
    s.add_argument("--raw", action="store_true", help="Use original full frames without a pose file")
    args = parser.parse_args()
    if args.cmd == "overview":
        overview()
        return
    if args.cmd == "export":
        export(args.batch)
        return
    for video in args.videos:
        make_sheet(args.exercise,video,args.start,args.stop,args.step,args.origin,args.raw)


if __name__ == "__main__":
    main()
