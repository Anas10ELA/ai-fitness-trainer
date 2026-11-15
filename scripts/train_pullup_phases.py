"""Frozen source-group pilot for four unmerged pull-up phases, CPU reproducible.

Commands are deliberately separate: freeze -> train -> evaluate. Test sources
are not loaded by train, and live checkpoints are never written.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset

from dl_engine import DLEngine
from offline_analysis.phase_model import (VERSION, PullupPhaseClassifier,
    build_phase_input, decode_probabilities)
from offline_analysis.segmentation import PHASE_VOCAB, canonical_phases, segment_repetitions
from rep_policy import resolve_rep_policy
from scripts.audit_exercise_collection import sha256
from scripts.train_dl_v4 import StandardScaler, WindowNet, apply_boundary_downweight
from scripts.upper_body_review import match_events


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/pullup_phase_v1'
PROTOCOL = ROOT / 'data/annotations/pullup_phase_protocol_v1.json'
LABELS = ROOT / 'results/upper_body_review/training_view/pullup'
CODE = ('offline_analysis/phase_model.py', 'offline_analysis/segmentation.py',
        'scripts/train_pullup_phases.py', 'scripts/train_dl_v4.py', 'dl_engine.py', 'rep_policy.py')


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def validate_partition(records):
    names, groups, hashes = set(), {}, {}
    for r in records:
        if r['split'] not in ('train', 'validation', 'test') or not r['group'] or r['video'] in names:
            raise ValueError('Invalid or duplicate source assignment')
        names.add(r['video'])
        for key, table in ((r['group'], groups), (r['raw_sha256'], hashes)):
            if key in table and table[key] != r['split']:
                raise ValueError('Source group or exact raw duplicate crosses partitions')
            table[key] = r['split']
    if {r['split'] for r in records} != {'train', 'validation', 'test'}:
        raise ValueError('All three partitions are required')


def freeze():
    protocol = json.loads(PROTOCOL.read_text())
    audit_path = OUT / 'source_audit.json'
    audit = {r['video']:r for r in json.loads(audit_path.read_text())}
    if {r['video'] for r in protocol['sources']} != set(audit):
        raise ValueError('Protocol must account for every audited local source')
    records = [{**audit[r['video']], **r} for r in protocol['sources']]
    validate_partition(records)
    for r in records:
        if (sha256(ROOT/'data/raw/pullup'/(r['video']+'.mp4')) != r['raw_sha256']
                or sha256(ROOT/'data/processed/pullup'/(r['video']+'.npz')) != r['pose_sha256']
                or sha256(LABELS/(r['video']+'.npz')) != r['label_sha256']):
            raise ValueError('Audited source changed')
    record = dict(protocol=protocol, protocol_sha256=sha256(PROTOCOL), source_audit_sha256=sha256(audit_path),
                  code_sha256={p:sha256(ROOT/p) for p in CODE}, sources=records,
                  live_checkpoint_sha256=sha256(ROOT/'checkpoints_v3/dl_model_pullup.pt'))
    path = OUT/'frozen_inputs.json'
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError('Frozen inputs changed; start a new experiment version')
    write_json(path, record)
    print(json.dumps({split:dict(videos=sum(r['split']==split for r in records),
        groups=len({r['group'] for r in records if r['split']==split})) for split in ('train','validation','test')}))


def frozen_inputs():
    frozen = json.loads((OUT/'frozen_inputs.json').read_text())
    if sha256(PROTOCOL) != frozen['protocol_sha256']:
        raise ValueError('Protocol changed after freezing')
    for p, digest in frozen['code_sha256'].items():
        if sha256(ROOT/p) != digest:
            raise ValueError(f'Experiment code changed: {p}')
    validate_partition(frozen['sources'])
    return frozen


def load_clips(frozen, splits):
    clips = []
    for record in frozen['sources']:
        if record['split'] not in splits:
            continue
        stem = record['video']
        pose_path, label_path = ROOT/'data/processed/pullup'/(stem+'.npz'), LABELS/(stem+'.npz')
        if (sha256(pose_path) != record['pose_sha256'] or sha256(label_path) != record['label_sha256']
                or sha256(ROOT/'data/raw/pullup'/(stem+'.mp4')) != record['raw_sha256']):
            raise ValueError(f'Frozen pose/labels changed: {stem}')
        # These are existing local annotation files, not uploaded/downloaded pickle.
        with np.load(pose_path, allow_pickle=False) as pose, np.load(label_path, allow_pickle=True) as label:
            kp, scores, ids = pose['keypoints'], pose['scores'], pose['frame_ids']
            phases = canonical_phases(label['frame_states'], label['state_names'], 'pullup')
            if len(kp) != len(phases) or not np.array_equal(kp, label['keypoints']):
                raise ValueError(f'Pose/label alignment mismatch: {stem}')
            if ids.shape != phases.shape or np.any(np.diff(ids) <= 0):
                raise ValueError('Invalid source frame IDs')
            times = ids.astype(float) / record['nominal_fps']
            tracks = pose.get('track_ids', np.zeros(len(ids), int))
            segments = np.cumsum(np.r_[True, (np.diff(ids) != 1) | (np.diff(tracks) != 0)]) - 1
            batch = build_phase_input(kp, scores, times, segments, frozen['protocol']['parameters'])
            cycles, _ = segment_repetitions(times, phases, segments)
            clips.append(dict(record=record, batch=batch, labels=phases[batch.source_rows],
                raw_keypoints=kp[batch.source_rows], frame_ids=ids[batch.source_rows],
                phase_reference_seconds=[float(times[r.end]) for r in cycles],
                declared_reference_seconds=times[label['rep_ends']].tolist()))
    return clips


def phase_metrics(truth, predicted, classes=4):
    y, p = np.asarray(truth), np.asarray(predicted)
    if y.shape != p.shape or not len(y) or np.any((y < 0) | (y >= classes)) or np.any((p < -1) | (p >= classes)):
        raise ValueError('Invalid classification labels')
    matrix = np.zeros((classes, classes+1), int)
    np.add.at(matrix, (y, np.where(p < 0, classes, p)), 1)
    support = matrix.sum(1)
    tp = np.diag(matrix[:, :classes])
    recall = np.divide(tp, support, out=np.zeros(classes), where=support > 0)
    predicted_support = matrix[:, :classes].sum(0)
    f1 = np.divide(2*tp, support+predicted_support, out=np.zeros(classes), where=support+predicted_support > 0)
    return dict(accuracy=float(np.mean(y==p)), coverage=float(np.mean(p>=0)),
        balanced_accuracy=float(recall[support>0].mean()), macro_f1=float(f1[support>0].mean()),
        recall=[float(v) if n else None for v,n in zip(recall,support)],
        support=support.tolist(), confusion_true_by_predicted_then_unknown=matrix.tolist())


def training_arrays(clips, parameters):
    if not clips or any(c['record']['split'] != 'train' for c in clips):
        raise ValueError('Only training sources may enter fitting arrays')
    usable = [c['batch'].valid_pose for c in clips]
    if any(not m.any() for m in usable):
        raise ValueError('Training source has no visible arm')
    totals = {}
    for c, mask in zip(clips, usable):
        group = c['record']['group']
        totals[group] = totals.get(group, 0) + int(mask.sum())
    if len(totals) < 2:
        raise ValueError('Need at least two training source groups')
    x = np.concatenate([c['batch'].windows[m] for c,m in zip(clips,usable)])
    y = np.concatenate([c['labels'][m] for c,m in zip(clips,usable)])
    group_w = np.concatenate([np.full(int(m.sum()), len(x)/(len(totals)*totals[c['record']['group']]))
                              for c,m in zip(clips,usable)])
    counts = np.bincount(y, weights=group_w, minlength=4)
    if np.any(counts == 0):
        raise ValueError('Every phase needs training support')
    alpha = counts.sum() / (4*counts)
    boundary = np.concatenate([apply_boundary_downweight(np.ones(len(c['labels'])), c['labels'],
        parameters['boundary_radius'], parameters['boundary_factor'])[m] for c,m in zip(clips,usable)])
    weights = group_w * alpha[y] * boundary
    return x, y, (weights / weights.mean()).astype(np.float32)


def source_validation_loss(model, scaler, clips):
    if not clips or any(c['record']['split'] != 'validation' for c in clips):
        raise ValueError('Model selection requires validation sources, never test sources')
    losses, truth, predicted = [], [], []
    model.eval()
    with torch.no_grad():
        for c in clips:
            batch = c['batch']
            logits = model(torch.from_numpy(scaler.transform(batch.windows)))
            keep = torch.from_numpy(batch.valid_pose)
            if not bool(keep.any()):
                raise ValueError('Validation source has no visible arm')
            losses.append(float(torch.nn.functional.cross_entropy(logits[keep], torch.tensor(c['labels'][batch.valid_pose]))))
            truth.extend(c['labels'].tolist())
            predicted.extend(np.where(batch.valid_pose, logits.argmax(1).numpy(), -1).tolist())
    return float(np.mean(losses)), phase_metrics(truth, predicted)


def train():
    frozen = frozen_inputs(); p = frozen['protocol']['parameters']
    if (OUT/'model.pt').exists() or (OUT/'linear_baseline.npz').exists():
        raise FileExistsError('Training artifacts already exist; no silent retraining of this experiment')
    clips = load_clips(frozen, {'train','validation'})
    training = [c for c in clips if c['record']['split']=='train']
    validation = [c for c in clips if c['record']['split']=='validation']
    np.random.seed(p['seed']); torch.manual_seed(p['seed']); torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, weights = training_arrays(training, p)
    scaler = StandardScaler().fit(x)
    x_scaled = scaler.transform(x)
    linear = LogisticRegression(C=p['linear_c'], max_iter=2000, random_state=p['seed'])
    linear.fit(x_scaled, y, sample_weight=weights)
    model = WindowNet(x.shape[1], 4, dropout=p['dropout'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=p['learning_rate'], weight_decay=p['weight_decay'])
    loader = DataLoader(TensorDataset(torch.from_numpy(x_scaled), torch.tensor(y), torch.from_numpy(weights)),
                        batch_size=min(p['batch_size'], len(x)), shuffle=True, drop_last=True)
    if len(x) < 2:
        raise ValueError('Insufficient training samples')
    best_loss, best_state, best_epoch, idle, history = np.inf, None, 0, 0, []
    for epoch in range(1, p['epochs']+1):
        model.train(); losses=[]
        for xb, yb, wb in loader:
            optimizer.zero_grad()
            loss = (torch.nn.functional.cross_entropy(model(xb), yb, reduction='none') * wb).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step(); losses.append(float(loss.detach()))
        val_loss, metric = source_validation_loss(model, scaler, validation)
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation_loss=val_loss,
                            validation_macro_f1=metric['macro_f1'], validation_coverage=metric['coverage']))
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, idle = val_loss, epoch, 0
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            idle += 1
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps(history[-1]), flush=True)
        if idle >= p['patience']:
            break
    if best_state is None:
        raise RuntimeError('No valid model selected')
    metadata = dict(version=VERSION, production_ready=False, state_names=list(PHASE_VOCAB['pullup']),
        parameters=p, best_epoch=best_epoch, validation_selection_loss=best_loss,
        frozen_inputs_sha256=sha256(OUT/'frozen_inputs.json'),
        source_membership=[{k:r[k] for k in ('video','group','split','raw_sha256','pose_sha256','label_sha256')} for r in frozen['sources']],
        feature_contract='confidence_masked_pixels_causal_fixed_hz_windows_with_slope',
        clock='source_frame_over_nominal_fps_assumed_cfr', test_used_for_training=False)
    torch.save(dict(**metadata, model_state=best_state, scaler_mean=scaler.mean_, scaler_std=scaler.std_), OUT/'model.pt')
    np.savez_compressed(OUT/'linear_baseline.npz', coefficients=linear.coef_, intercept=linear.intercept_,
                        classes=linear.classes_, scaler_mean=scaler.mean_, scaler_std=scaler.std_)
    write_json(OUT/'training_report.json', dict(**metadata, training_windows=len(x), history=history,
        validation_source_count=len(validation), candidate_sha256=sha256(OUT/'model.pt'),
        limitations=['Only one dense boundary correction; other phase labels need independent review',
                     'Visual source grouping is not verified athlete identity',
                     'Confidence masking and source/class balancing are frozen engineering choices',
                     'The new four-class checkpoint is incompatible with the merged live-counter contract']))
    print(json.dumps(dict(best_epoch=best_epoch, epochs_run=epoch, training_windows=len(x), test_loaded=False)), flush=True)


def _linear_probabilities(batch, path):
    with np.load(path, allow_pickle=False) as model:
        if not np.array_equal(model['classes'], np.arange(4)):
            raise ValueError('Linear baseline class order changed')
        x = (batch.windows-model['scaler_mean'])/model['scaler_std']
        logits = x @ model['coefficients'].T + model['intercept']
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return values/values.sum(axis=1, keepdims=True)


def _live_baseline(clip, hz):
    closed, away = resolve_rep_policy('pullup')
    engine = DLEngine('pullup', checkpoint_dir=str(ROOT/'checkpoints_v3'), device='cpu',
                      smooth_window=5, require_closed=closed, away_min_sec=away)
    batch = clip['batch']; events=[]; previous=0; states=[]
    mapping = {'pu_down':0, 'pu_pulling':1, 'pu_top':2}
    for i, kp in enumerate(clip['raw_keypoints']):
        if i and batch.segments[i] != batch.segments[i-1]:
            engine.reset_window()
        result = engine.update(kp, infer_fps=hz)
        if not result.ready:
            raise RuntimeError('Live checkpoint failed')
        states.append(mapping[result.state_name])
        if result.reps > previous:
            events.append(float(batch.seconds[i]))
        previous = result.reps
    return np.asarray(states), events


def evaluate():
    frozen = frozen_inputs(); p=frozen['protocol']['parameters']; torch.set_num_threads(1)
    if (OUT/'evaluation.json').exists():
        raise FileExistsError('This held-out evaluation was already published; do not tune and overwrite it')
    if sha256(ROOT/'checkpoints_v3/dl_model_pullup.pt') != frozen['live_checkpoint_sha256']:
        raise ValueError('Live baseline changed since freezing')
    model = PullupPhaseClassifier(OUT/'model.pt')
    if model.metadata['frozen_inputs_sha256'] != sha256(OUT/'frozen_inputs.json'):
        raise ValueError('Checkpoint and experiment inputs disagree')
    identity = dict(frozen_inputs_sha256=sha256(OUT/'frozen_inputs.json'),
                    candidate_sha256=sha256(OUT/'model.pt'), linear_sha256=sha256(OUT/'linear_baseline.npz'))
    lock = OUT/'evaluation_lock.json'
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise ValueError('Evaluation inputs changed after the first attempt')
    write_json(lock, identity)
    clips = load_clips(frozen, {'validation','test'})
    records=[]
    for c in clips:
        batch=c['batch']; y=c['labels']; collapsed=np.where(y==3,0,y)
        item=dict(video=c['record']['video'], group=c['record']['group'], split=c['record']['split'],
                  boundary_reviewed=c['record']['boundary_reviewed'], declared_reps=c['record']['declared_reps'],
                  phase_reference_seconds=c['phase_reference_seconds'], declared_reference_seconds=c['declared_reference_seconds'], models={})
        trace=dict(seconds=batch.seconds, source_frame=c['frame_ids'], truth=y)
        for name, probabilities in (('mlp',model.probabilities(batch)), ('linear',_linear_probabilities(batch,OUT/'linear_baseline.npz'))):
            decoded=decode_probabilities(batch,probabilities,p)
            pred=decoded['smoothed_states']; trace[name]=pred
            events=[float(batch.seconds[r.end]) for r in decoded['complete_reps']]
            item['models'][name]=dict(raw_phase_metrics=phase_metrics(y,decoded['raw_states']),
                smoothed_phase_metrics=phase_metrics(y,pred),
                collapsed_phase_metrics=phase_metrics(collapsed,np.where(pred==3,0,pred),3),
                predicted_completion_seconds=events, predicted_reps=len(events),
                absolute_count_error_vs_declared=abs(len(events)-c['record']['declared_reps']),
                events_against_phase_labels=match_events(c['phase_reference_seconds'],events,p['completion_tolerance_sec']),
                events_against_declared_bounds=match_events(c['declared_reference_seconds'],events,p['completion_tolerance_sec']))
        states, events=_live_baseline(c,p['target_hz']); trace['live_merged']=states
        item['models']['live_merged']=dict(collapsed_phase_metrics=phase_metrics(collapsed,states,3),
            predicted_completion_seconds=events, predicted_reps=len(events),
            absolute_count_error_vs_declared=abs(len(events)-c['record']['declared_reps']),
            events_against_phase_labels=match_events(c['phase_reference_seconds'],events,p['completion_tolerance_sec']),
            events_against_declared_bounds=match_events(c['declared_reference_seconds'],events,p['completion_tolerance_sec']))
        dest=OUT/'predictions'/c['record']['split']/(c['record']['video']+'.csv')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream); writer.writerow(trace); writer.writerows(zip(*trace.values()))
        records.append(item)
    summary={}
    for split in ('validation','test'):
        group=[r for r in records if r['split']==split]; summary[split]={}
        for name in ('mlp','linear','live_merged'):
            metrics=[r['models'][name] for r in group]
            result=dict(sources=len(group), source_mean_collapsed_accuracy=float(np.mean([m['collapsed_phase_metrics']['accuracy'] for m in metrics])),
                mean_absolute_count_error_vs_declared=float(np.mean([m['absolute_count_error_vs_declared'] for m in metrics])))
            if name!='live_merged':
                for kind in ('raw','smoothed'):
                    result[kind+'_source_mean_macro_f1']=float(np.mean([m[kind+'_phase_metrics']['macro_f1'] for m in metrics]))
                    result[kind+'_source_mean_balanced_accuracy']=float(np.mean([m[kind+'_phase_metrics']['balanced_accuracy'] for m in metrics]))
                result['source_mean_coverage']=float(np.mean([m['smoothed_phase_metrics']['coverage'] for m in metrics]))
            for reference in ('phase_labels','declared_bounds'):
                tp,fp,fn=[sum(m['events_against_'+reference][k] for m in metrics) for k in ('tp','fp','fn')]
                result['events_against_'+reference]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
            summary[split][name]=result
    write_json(OUT/'evaluation.json',dict(**identity,status='internal_source_group_holdout_with_weak_labels',
        production_promoted=False, source_summary=summary, clips=records,
        limitations=['One test visual group (four related clips), not four independent subjects',
                     'Historical live-checkpoint training membership is unknown; comparison is diagnostic',
                     'Most phase and rep-boundary labels were not densely reviewed; both event definitions reported',
                     'All models replay at the frozen 15-Hz clock; this is not a camera end-to-end benchmark',
                     'No external reserved source was used; no form-quality or safety validation',
                     'New MLP and linear model training/selection excluded the test group']))
    print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('freeze','train','evaluate'))
    args=p.parse_args()
    {'freeze':freeze,'train':train,'evaluate':evaluate}[args.command]()


if __name__=='__main__':
    main()
