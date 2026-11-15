"""Replay labelled push-up clips through the LIVE path and compare with upload results.

Per clip, frame by frame at the clip's clock: the live keypoints (causal gate
output stored as 'keypoints'), the live rep counter (DLEngine 'pushup'), then
LiveFormCoach. Reports live rep counts against the offline segmentation, and
the clip decision (>= half the judged reps outside the range) against the label.

Caveat printed with the result: the installed norms were built from all good
side-view clips, so GOOD clips are judged in-sample here (optimistic); BAD clips
never contributed to the norms.

    python -m scripts.replay_live_form
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'results/form_dataset/pushup'


def replay(folder, fps=15.):
    from dl_engine import DLEngine
    from live_form import LiveFormCoach
    with np.load(folder/'pose.npz', allow_pickle=False) as z:
        kp, sc, ids = z['keypoints'].astype(np.float64), z['scores'], z['frame_ids']
    engine = DLEngine(exercise='pushup', checkpoint_dir=str(ROOT/'checkpoints_v3'))
    coach = LiveFormCoach('pushup')
    verdicts, reps = [], 0
    for frame_kp, frame_sc, frame_id in zip(kp, sc, ids):
        now = float(frame_id) / fps
        result = engine.update(frame_kp.astype(np.float32), infer_fps=fps, now=now)
        if result.ready:
            reps = result.reps
        before = coach.verdict
        verdict = coach.observe(now, frame_kp, np.clip(np.nan_to_num(frame_sc), 0, 1))
        if verdict is not before:
            verdicts.append(dict(rep=verdict.rep, at=round(now, 2), status=verdict.status, issues=verdict.issues))
    return dict(engine=reps, coach=coach.reps), verdicts


def main():
    from offline_analysis.form_norms import analyse_pose_file
    rows = []
    for meta_path in sorted(DATA.glob('*_side/meta.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        live_reps, verdicts = replay(meta_path.parent)
        offline_reps = len(analyse_pose_file(meta_path.parent/'pose.npz')['reps'])
        judged = [v for v in verdicts if v['status'] in ('within_correct_range', 'issues_found', 'partly_within_correct_range')]
        failed = [v for v in judged if v['issues']]
        share = len(failed) / len(judged) if judged else None
        rows.append(dict(clip=meta['id'], label=meta['label'], live_reps=live_reps['coach'], engine_reps=live_reps['engine'], offline_reps=offline_reps,
                         judged=len(judged), failed=len(failed), flagged=None if share is None else share >= .5,
                         view_refused=sum(v['status'] == 'view_not_side' for v in verdicts),
                         tracking_refused=sum(v['status'] == 'tracking_unreliable' for v in verdicts),
                         issues=sorted({i for v in failed for i in v['issues']})))
        r = rows[-1]
        print('%-34s %-4s live reps %2d (old counter %2d) / offline %2d | judged %2d failed %2d flagged %-5s view-refused %d tracking-refused %d %s' % (
            r['clip'][11:], r['label'], r['live_reps'], r['engine_reps'], r['offline_reps'], r['judged'], r['failed'],
            r['flagged'], r['view_refused'], r['tracking_refused'], r['issues']), flush=True)
    bad = [r for r in rows if r['label'] == 'bad' and r['flagged'] is not None]
    good = [r for r in rows if r['label'] == 'good' and r['flagged'] is not None]
    print(json.dumps(dict(bad_flagged=f'{sum(r["flagged"] for r in bad)}/{len(bad)}',
                          good_passed=f'{sum(not r["flagged"] for r in good)}/{len(good)}',
                          undecided=sum(r['flagged'] is None for r in rows),
                          live_vs_offline_reps=f'{sum(r["live_reps"] for r in rows)} vs {sum(r["offline_reps"] for r in rows)}',
                          caveat='good clips are in the installed norms (in-sample); bad clips are not'), indent=2))


if __name__ == '__main__':
    main()
