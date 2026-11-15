"""Versioned upper-body review and event-level external evaluation tools."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.audit_exercise_collection import sha256
from scripts.phase_review import ROOT, build_excerpt, source

OUT = ROOT / "results/upper_body_review"
ANN = ROOT / "data/annotations"
PROTOCOL = ANN / "upper_body_eval_protocol_v1.json"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def screening(external=False):
    records = json.loads(PROTOCOL.read_text())["sources"] if external else [
        dict(exercise="pushup", video=p.stem, origin="legacy")
        for p in sorted((ROOT / "data/labeled_v2/pushup").glob("*.npz"))]
    for page in range(0,len(records),6):
        group = records[page:page+6]
        canvas = np.zeros((len(group)*138, 8*155,3),np.uint8)
        for row,r in enumerate(group):
            video,_ = source(r["exercise"],r["video"],r["origin"])
            cap = cv2.VideoCapture(str(video))
            try:
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                for col,frame_id in enumerate(np.linspace(0,max(n-1,0),8).astype(int)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame_id))
                    ok,frame = cap.read()
                    if not ok:
                        raise ValueError(f"Cannot decode {video}:{frame_id}")
                    h,w = frame.shape[:2]
                    scale = min(155/w,110/h)
                    small = cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))))
                    y,x = row*138,col*155
                    canvas[y:y+small.shape[0],x:x+small.shape[1]] = small
                    cv2.putText(canvas,str(frame_id),(x+2,y+121),0,.36,(0,220,255),1)
                cv2.putText(canvas,r["video"],(3,row*138+136),0,.39,(255,255,255),1)
            finally:
                cap.release()
        path = OUT / "screening" / f"{'external' if external else 'pushup'}_{page:02}.jpg"
        path.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(path),canvas):
            raise OSError(path)
        print(path,flush=True)


def freeze_sources():
    records = json.loads(PROTOCOL.read_text())["sources"]
    records += [dict(exercise=ex,video=p.stem,origin="legacy") for ex in ("pullup","pushup")
                for p in sorted((ROOT / "data/labeled_v2" / ex).glob("*.npz"))]
    rows=[]
    for r in records:
        video,pose = source(r["exercise"],r["video"],r["origin"])
        cap = cv2.VideoCapture(str(video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()
        import hashlib
        raw_hash,pose_hash=sha256(video),sha256(pose)
        row=dict(**r,raw_sha256=raw_hash,pose_sha256=pose_hash,nominal_fps=fps,
                 fingerprint=hashlib.sha256(bytes.fromhex(raw_hash)+bytes.fromhex(pose_hash)).hexdigest())
        old=ROOT / "data/labeled_v2" / r["exercise"] / (r["video"]+".npz")
        if r["origin"]=="legacy":
            row["label_sha256"]=sha256(old)
        rows.append(row)
    path=OUT / "source_snapshot.json"
    if path.exists() and json.loads(path.read_text()) != rows:
        raise ValueError("Frozen sources changed; use a new review version")
    write_json(path,rows)
    print(path)


def match_events(reference_seconds, predicted_seconds, tolerance):
    """One-to-one matching: maximize matched completions, then minimize time error."""
    refs,preds = (np.asarray(a,dtype=float) for a in (reference_seconds,predicted_seconds))
    if (refs.ndim!=1 or preds.ndim!=1 or not np.isfinite(refs).all() or not np.isfinite(preds).all()
            or not np.isfinite(tolerance) or tolerance<0 or np.any(np.diff(refs)<=0)
            or np.any(np.diff(preds)<=0)):
        raise ValueError("Events must be finite, strictly increasing seconds with valid tolerance")
    pairs=[]
    if len(refs) and len(preds):
        distance=np.abs(preds[:,None]-refs[None,:])
        penalty=(len(refs)+len(preds)+1)*(tolerance+1)
        cost=np.full((len(preds),len(refs)+len(preds)),penalty)
        cost[:,:len(refs)]=np.where(distance<=tolerance+1e-9,distance,2*penalty)
        row,col=linear_sum_assignment(cost)
        pairs=[dict(predicted_index=int(i),reference_index=int(j),
                    timing_error_sec=float(preds[i]-refs[j])) for i,j in zip(row,col)
               if j<len(refs) and distance[i,j]<=tolerance+1e-9]
    tp=len(pairs); fp=len(preds)-tp; fn=len(refs)-tp
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                matched_completion_mae_sec=float(np.mean([abs(p["timing_error_sec"]) for p in pairs])) if pairs else None,
                matches=pairs,unmatched_prediction_indices=[i for i in range(len(preds)) if i not in {p['predicted_index'] for p in pairs}],
                unmatched_reference_indices=[i for i in range(len(refs)) if i not in {p['reference_index'] for p in pairs}])


def trace_legacy():
    import torch
    from dl_engine import DLEngine
    from rep_policy import resolve_rep_policy
    from scripts.audit_upper_body import load_labeled
    torch.set_num_threads(1)
    for ex in ("pullup","pushup"):
        rc,away=resolve_rep_policy(ex)
        engine=DLEngine(ex,checkpoint_dir=str(ROOT / "checkpoints_v3"),device="cpu",
                        smooth_window=5,require_closed=rc,away_min_sec=away)
        for path in sorted((ROOT / "data/labeled_v2" / ex).glob("*.npz")):
            kp,ids,truth,names,_,fps,_,_=load_labeled(ex,path)
            engine.reset(); rows=[]; count=0
            for i,k in enumerate(kp):
                if i and ids[i]!=ids[i-1]+1:
                    engine.reset_window()
                result=engine.update(k,infer_fps=fps)
                rows.append([i,int(ids[i]),float(ids[i]/fps),names[int(truth[i])],
                             names[engine._smoother._buf[-1]],result.state_name,result.confidence,
                             result.reps,result.reps-count])
                count=result.reps
            dest=OUT / "legacy_traces" / ex / (path.stem+".csv")
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open("w",newline="",encoding="utf-8") as f:
                w=csv.writer(f)
                w.writerow(["pose_row","source_frame","source_seconds","label","raw_prediction",
                            "smoothed_prediction","raw_confidence","reps","count_event"])
                w.writerows(rows)
    print(OUT / "legacy_traces")


def reviewed_records():
    snapshot=json.loads((OUT / "source_snapshot.json").read_text())
    lookup={(r["origin"],r["exercise"],r["video"]):r for r in snapshot}
    manifest=json.loads((ANN / "upper_body_boundaries_v1.json").read_text())
    output=[]
    for r in manifest["excerpts"]:
        r=r.copy()
        frozen=lookup[r["origin"],r["exercise"],r["video"]]
        r["fingerprint"]=frozen["fingerprint"]
        if "label_sha256" in frozen:
            r["supersedes_label_sha256"]=frozen["label_sha256"]
        clip,data=build_excerpt(r)
        output.append((r,clip,data,frozen))
    return manifest,output


def export_reviewed():
    manifest,records=reviewed_records()
    for r,clip,data,_ in records:
        folder="evaluation_labels" if r["origin"]=="external" else "development_labels"
        dest=OUT / folder / r["exercise"] / (clip+".npz")
        dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,**data)
    write_json(OUT / "reviewed_summary.json",[
        dict(exercise=r["exercise"],video=r["video"],origin=r["origin"],variant=r["variant"],
             frames=len(d["frame_states"]),complete_reps=len(d["rep_ends"])) for r,_,d,_ in records])
    print(OUT / "reviewed_summary.json")


def stage_training_view():
    """Opt-in development copies only; external evaluation files never enter here."""
    from scripts.train_dl_v4 import load_exercise_videos, split_videos
    _, records = reviewed_records()
    fixes = {(r["exercise"], r["video"]): data for r, _, data, _ in records if r["origin"] == "legacy"}
    variants = json.loads((ANN / "upper_body_variants_v1.json").read_text())["clips"]
    by_video = {r["video"]: r for r in variants}
    originals = list((ROOT / "data/labeled_v2/pushup").glob("*.npz"))
    if len(by_video) != len(variants) or set(by_video) != {p.stem for p in originals}:
        raise ValueError("Variant review must cover every original pushup exactly once")
    snapshot = json.loads((OUT / "source_snapshot.json").read_text())
    planned = []
    for meta in snapshot:
        if meta["origin"] != "legacy":
            continue
        ex, stem = meta["exercise"], meta["video"]
        original = ROOT / "data/labeled_v2" / ex / (stem + ".npz")
        _, pose = source(ex, stem, "legacy")
        if sha256(original) != meta["label_sha256"] or sha256(pose) != meta["pose_sha256"]:
            raise ValueError(f"Development source changed: {stem}")
        reviewed = (ex, stem) in fixes
        if reviewed:
            data = dict(fixes[ex, stem])
        else:
            with np.load(original, allow_pickle=True) as saved:
                data = dict(saved)
            if "keypoints" not in data:
                with np.load(pose, allow_pickle=False) as saved:
                    data["keypoints"] = saved["keypoints"]
        if len(data["keypoints"]) != len(data["frame_states"]):
            raise ValueError(f"Misaligned development source: {stem}")
        variant = by_video[stem]["variant"] if ex == "pushup" else "not_variant_screened"
        if ex == "pushup" and variant not in {"standard_floor_candidate", "knee_supported_pushup"}:
            raise ValueError(f"Unsupported reviewed variant: {variant}")
        group = (f"legacy/pushup/visual_group/{by_video[stem]['source_group']}" if ex == "pushup"
                 else str(data.get("source_group", f"legacy/{ex}/{stem}")))
        folder = "variant_labels/knee_supported" if variant == "knee_supported_pushup" else "training_view"
        dest = OUT / folder / ex / (stem + ".npz")
        data.update(video_id=stem, source_video=stem, source_group=group,
                    source_fingerprint=meta["fingerprint"], exercise_variant=variant,
                    dataset_role="development_candidate", boundary_reviewed=reviewed)
        planned.append((dest, data, dict(exercise=ex, video=stem, variant=variant,
            source_group=group, boundary_reviewed=reviewed, complete_reps=len(data["rep_starts"]),
            path=dest.relative_to(ROOT).as_posix())))
    expected = {p for p, _, _ in planned}
    existing = set((OUT / "training_view").rglob("*.npz")) | set((OUT / "variant_labels").rglob("*.npz"))
    if existing - expected:
        raise ValueError("Stale labels in staging; move them out before rebuilding")
    for dest, data, _ in planned:
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, **data)
    splits = {}
    for ex in ("pullup", "pushup"):
        videos, _ = load_exercise_videos(ex, ROOT / "data/processed", OUT / "training_view", verbose=False)
        splits[ex] = {name: [dict(video=v.vid_key, group=v.source_group) for v in partition]
                      for name, partition in zip(("train", "validation", "test"), split_videos(videos))}
    write_json(OUT / "training_view_manifest.json", dict(
        status="opt_in_assistant_review_proposal_not_coach_approved", sources=[r for _, _, r in planned],
        preview_split_seed=42, preview_splits=splits,
        limitations=["Pushup groups are conservative visual source clusters, not verified identities",
                     "Pullup groups are per source video; cross-video subject overlap remains unverified",
                     "Unreviewed boundaries and historic quality labels are preserved, not newly validated",
                     "External evaluation sources are excluded from all development copies"]))
    print(OUT / "training_view_manifest.json")


def causal_sample_indices(seconds, hz):
    seconds=np.asarray(seconds,dtype=float)
    if (seconds.ndim!=1 or not len(seconds) or not np.isfinite(seconds).all()
            or np.any(np.diff(seconds)<=0) or not np.isfinite(hz) or hz<=0):
        raise ValueError("Need increasing finite timestamps and positive cadence")
    grid=np.arange(seconds[0],seconds[-1]+1e-9,1/hz)
    return np.unique(np.maximum(0,np.searchsorted(seconds,grid+1e-9,side="right")-1))


def peak_is_visible(keypoints, scores, minimum_score, maximum_angle):
    from angles import calculate_angle
    arms=[]
    for indices in ((5,7,9),(6,8,10)):
        points=keypoints[list(indices)]
        confidence=float(np.min(scores[list(indices)]))
        if (not np.isfinite(points).all() or not np.isfinite(confidence) or confidence<minimum_score
                or np.any(np.all(points==0,axis=1))):
            continue
        angle=calculate_angle(*points)
        if angle>0:
            arms.append((confidence,angle))
    return bool(arms and max(arms)[1]<=maximum_angle)


def evaluate_reviewed():
    import torch
    from dl_engine import DLEngine, _RepCounterFSM, _fsm_timing_for
    from rep_policy import resolve_rep_policy
    protocol=json.loads(PROTOCOL.read_text())
    manifest,records=reviewed_records()
    frozen=json.loads((OUT / "source_snapshot.json").read_text())
    legacy_hashes={r["raw_sha256"] for r in frozen if r["origin"]=="legacy"}
    selected={(r["exercise"],r["video"]) for r in protocol["sources"]}
    included={(r["exercise"],r["video"]) for r,_,_,_ in records if r["origin"]=="external"}
    excluded={(r["exercise"],r["video"]) for r in manifest["external_exclusions"]}
    if included & excluded or included | excluded != selected:
        raise ValueError("Every frozen evaluation source needs inclusion OR an explicit exclusion")
    if any(meta["raw_sha256"] in legacy_hashes for r,_,_,meta in records if r["origin"]=="external"):
        raise ValueError("External source duplicates a legacy source")
    identity = dict(protocol_sha256=sha256(PROTOCOL),
        annotation_sha256=sha256(ANN / "upper_body_boundaries_v1.json"),
        source_snapshot_sha256=sha256(OUT / "source_snapshot.json"),
        checkpoint_sha256={ex:sha256(ROOT / "checkpoints_v3" / f"dl_model_{ex}.pt") for ex in ("pullup","pushup")},
        code_sha256={p:sha256(ROOT / p) for p in (
            "scripts/upper_body_review.py", "scripts/phase_review.py", "dl_engine.py", "rep_policy.py", "angles.py")})
    lock = OUT / "evaluation_lock_v1.json"
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise ValueError("Frozen evaluation inputs changed; use a new evaluation version, not a silent rerun")
    write_json(lock, identity)
    torch.set_num_threads(1)
    output=[]
    for r,clip,data,meta in records:
        ex=r["exercise"]; fps=meta["nominal_fps"]
        rc,away=resolve_rep_policy(ex)
        engine=DLEngine(ex,checkpoint_dir=str(ROOT / "checkpoints_v3"),device="cpu",
                        smooth_window=5,require_closed=rc,away_min_sec=away)
        timing=_fsm_timing_for(ex)
        candidate=_RepCounterFSM(ex,engine.state_names,require_closed=True,
            open_dwell_sec=timing["open_dwell"],away_dwell_sec=timing["away_dwell"],
            cooldown_sec=timing["cooldown"],away_min_sec=away)
        seconds=data["frame_ids"].astype(float)/fps
        hz=min(float(protocol["inference_sampling_hz"]),fps)
        indices=causal_sample_indices(seconds,hz)
        refs=seconds[data["rep_ends"]]
        events={"app_default":[],"experimental_peak_guard":[]}
        counts={k:0 for k in events}; trace=[]
        guard=protocol["experimental_pullup_peak_guard"]
        for i in indices:
            result=engine.update(data["keypoints"][i],infer_fps=hz)
            if not result.ready:
                raise RuntimeError("Model prediction failed")
            visible=peak_is_visible(data["keypoints"][i],data["scores"][i],
                                    guard["minimum_arm_score"],guard["maximum_peak_elbow_deg"]) if ex=="pullup" else None
            state=result.state_name
            if ex=="pullup" and state=="pu_top" and not visible:
                state="pu_pulling"
            candidate.update(state,fps=hz)
            current={"app_default":result.reps,"experimental_peak_guard":candidate.reps if ex=="pullup" else result.reps}
            for mode,n in current.items():
                if n>counts[mode]: events[mode].append(float(seconds[i]))
                counts[mode]=n
            trace.append([int(i),int(data["frame_ids"][i]),float(seconds[i]),result.state_name,
                          result.confidence,visible,current["app_default"],current["experimental_peak_guard"]])
        dest=OUT / "event_traces" / r["origin"] / ex / (clip+".csv")
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["pose_row_in_excerpt","source_frame","source_seconds","state",
                                        "raw_confidence","peak_geometry_confirmed","app_reps","candidate_reps"])
            w.writerows(trace)
        metrics={}
        for mode,preds in events.items():
            metrics[mode]=dict(predicted_count=len(preds),reference_count=len(refs),
                absolute_count_error=abs(len(preds)-len(refs)),predicted_completion_seconds=preds,
                **match_events(refs,preds,protocol["completion_tolerance_seconds"]))
        output.append(dict(exercise=ex,video=r["video"],origin=r["origin"],variant=r["variant"],
                           source_fingerprint=meta["fingerprint"],inference_hz=hz,
                           reference_completion_seconds=refs.tolist(),metrics=metrics))
    external=[r for r in output if r["origin"]=="external"]
    aggregates={}
    for ex in ("pullup","pushup"):
        aggregates[ex]={}
        for mode in ("app_default","experimental_peak_guard"):
            selected_metrics=[r["metrics"][mode] for r in external if r["exercise"]==ex]
            tp,fp,fn=[sum(m[k] for m in selected_metrics) for k in ("tp","fp","fn")]
            aggregates[ex][mode]=dict(sources=len(selected_metrics),tp=tp,fp=fp,fn=fn,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                mean_absolute_count_error=float(np.mean([m["absolute_count_error"] for m in selected_metrics])) if selected_metrics else None)
    report=dict(status="external_source_separated_pilot_not_independent_human_ground_truth",
                **identity,
                parameters=protocol,selected_external_sources=len(selected),evaluated_external_sources=len(external),
                exclusions=manifest["external_exclusions"],external_metrics=aggregates,clips=output,
                limitations=["Assistant-reviewed boundaries, not independent human ground truth",
                    "No exact hash overlap with the 39 local labeled videos; shared subjects/re-encodes remain unverified",
                    "Selected excerpts only; exclusions must be reported as pipeline coverage failures",
                    "Reference completion is full visible return, while the current checkpoint merges return motion and rest",
                    "This evaluates count and completion timing, not movement safety, form quality or bar clearance",
                    "Experimental guard remains offline and was not tuned on external model results"])
    write_json(OUT / "event_evaluation.json",report)
    print(json.dumps(dict(coverage=[len(external),len(selected)],metrics=aggregates)),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("screen","screen-external","freeze","trace","export","stage","evaluate"))
    args=parser.parse_args()
    {"screen":screening,"screen-external":lambda:screening(True),"freeze":freeze_sources,
     "trace":trace_legacy,"export":export_reviewed,"stage":stage_training_view,"evaluate":evaluate_reviewed}[args.command]()


if __name__=="__main__":
    main()
