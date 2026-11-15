"""Compare automatically segmented uploaded cycles to ONE selected approved cycle."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from offline_analysis.features import upper_body_features
from offline_analysis.matching import ComparisonContext, compare_repetition, validate_context
from offline_analysis.normalization import normalize_spatial, resample_series
from offline_analysis.reference_band import JOINT_CHANNELS, annotate_phase, joint_band_timeline
from offline_analysis.reference_library import (DIAGNOSTIC, LIBRARY, bundle_path, choose_cycles, digest,
                                                load_reference, mode_of)
from offline_analysis.rep_assessment import phase_durations
from offline_analysis.smoothing import CAUSAL, RTS, stored_smoothing
from scripts.prepare_offline_pose import load_pose_input


UPLOAD_HZ = 15.
DIAGNOSTIC_WARNING = ('Diagnostic comparison against an UNREVIEWED clip: differences describe how two '
                      'recordings differ, not which one is correct.')
NO_REFERENCE_WARNING = 'No approved reference comparison or per-repetition quality score yet.'
REFERENCE_WARNING = ('Reference comparison reports 2D differences from one reviewed cycle '
                     'for a user-declared camera view; it is not a per-repetition quality score.')


def upload_features(pose_path, side, *, cfr_fps=UPLOAD_HZ, smoothing=CAUSAL):
    """Pose NPZ on the upload CFR clock -> torso-normalized upper-body features.

    smoothing selects which stored keypoints are measured. Two recordings are
    only comparable when both were smoothed the same way.
    """
    kp, scores, seconds, segments, ids, _ = load_pose_input(Path(pose_path), cfr_fps=cfr_fps)
    if smoothing == RTS:
        with np.load(pose_path, allow_pickle=False) as saved:
            if 'rts_keypoints' not in saved.files or saved['rts_keypoints'].shape != kp.shape:
                raise ValueError('This pose file has no two-pass smoothed keypoints')
            kp = saved['rts_keypoints']
    elif smoothing != CAUSAL:
        raise ValueError('Unknown pose smoothing')
    # A skipped source frame also ends a segment: never bridge it silently.
    segments = np.cumsum(np.r_[True, (np.diff(segments) != 0) | (np.diff(ids) != 1)])-1
    scores = np.where(np.isfinite(scores), np.clip(scores, 0, 1), 0.)
    spatial = normalize_spatial(kp, scores, seconds, segments)
    grid = resample_series(seconds, np.concatenate([spatial.body_xy, spatial.trajectory_xy], axis=2),
                           spatial.confidence, segments, target_hz=cfr_fps)
    return upper_body_features(grid.seconds, grid.segments, grid.values[:, :, :2],
                               grid.values[:, :, 2:], grid.confidence,
                               side=side, filter_edge=grid.filter_edge)


def _bounds(rep):
    a, (departure, turn) = rep['start_sec'], phase_durations(rep)
    return [a, a+departure, a+departure+turn, rep['end_sec']]


def compare_upload(report, folder, selection, *, root=LIBRARY, overlay_path=None):
    """Never raises for missing evidence: the timing report must survive."""
    result = dict(report, reps=[dict(rep) for rep in report['reps']])
    if not selection:
        result['reference_details'] = dict(status='not_selected', message='No reviewed reference selected.')
        return result
    try:
        data, context, reference, fingerprint = load_reference(selection['id'], root)
        if fingerprint != selection['manifest_sha256']:
            raise ValueError('Selected reference changed during processing')
        diagnostic = data['diagnostic']
        user_context = ComparisonContext(source_id=Path(folder).name, **selection['context'])
        validate_context(user_context, context, diagnostic=diagnostic)
        smoothing = data.get('smoothing', CAUSAL)
        user = upload_features(Path(folder)/'pose.npz', user_context.side, smoothing=smoothing)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        result['reference_comparison'] = 'unavailable'
        result['reference_details'] = dict(status='unavailable', message='Reference, view compatibility or pose evidence could not be verified.')
        return result
    band, aligned = data['band'], []
    for rep in result['reps']:
        try:
            compared = compare_repetition(user, reference, _bounds(rep), data['bounds'], user_context, context,
                                          diagnostic=diagnostic)
            aligned.append(compared['phases'])
            phases = [{key:value for key, value in phase.items() if key in
                       ('phase', 'status', 'user_duration_sec', 'reference_duration_sec', 'metrics')}
                      for phase in compared['phases']]
            if band:
                for phase in phases:
                    annotate_phase(phase, band)
            rep['reference_assessment'] = dict(status=compared['status'], mode=compared['mode'],
                duration_ratio=compared['duration_ratio'], phases=phases)
        except (ValueError, RuntimeError):
            rep['reference_assessment'] = dict(status='unavailable', duration_ratio=None, phases=[])
    complete = sum(rep['reference_assessment']['status'] == 'compared' for rep in result['reps'])
    result['reference_comparison'] = 'compared' if complete and complete == len(result['reps']) else 'partial_or_unavailable'
    result['reference_details'] = dict(status=result['reference_comparison'], id=selection['id'], title=data['title'],
        context=asdict(context), manifest_sha256=fingerprint, compared_cycles=complete,
        mode=mode_of(data), pose_smoothing=smoothing,
        spread=(dict(status='measured', **band) if band else
                dict(status='unavailable', reason='fewer_than_three_comparable_reference_cycles')),
        automatic_user_boundaries=True, view_source='user_declared_not_camera_verified',
        message=('2D differences from one UNREVIEWED clip chosen by the local operator; '
                 'it is not known to show correct form. Not a form score or safety assessment.'
                 if diagnostic else
                 '2D differences from one reviewed cycle; not a form score or safety assessment.'))
    result['reference_details']['joint_bands'] = dict(status='unavailable')
    if band and aligned and overlay_path is not None:
        ratios, codes = joint_band_timeline(user.seconds, aligned, band)
        if (codes >= 0).any():
            with Path(overlay_path).open('xb') as stream:
                np.savez_compressed(stream, version='joint_bands_v1', seconds=user.seconds, ratios=ratios,
                                    codes=codes, channels=JOINT_CHANNELS, side=user_context.side,
                                    diagnostic=diagnostic)
            result['reference_details']['joint_bands'] = dict(
                status='drawn_on_review_video', side=user_context.side, channels=list(JOINT_CHANNELS),
                smoothing_samples=5, assessed_samples=int((codes >= 0).any(axis=1).sum()),
                meaning='distance_from_reference_spread_not_form_quality')
    if complete and diagnostic:
        # Keep the "no approved reference" warning: it is still true.
        result['warnings'] = list(report.get('warnings', [])) + [DIAGNOSTIC_WARNING]
    elif complete:
        result['warnings'] = [REFERENCE_WARNING if w == NO_REFERENCE_WARNING else w
                              for w in report.get('warnings', [])]
    return result


def register_diagnostic_from_review(review_folder, rep, declared, identifier, title, *, root=LIBRARY):
    """Local operator tool: one cycle of a finished upload review -> UNREVIEWED bundle.

    Grants no approval. The bundle is stored under the diagnostic manifest
    version, so every comparison against it is labelled diagnostic_unrated.
    """
    review_folder = Path(review_folder).resolve()
    report = json.loads((review_folder/'report.json').read_text(encoding='utf-8'))
    if report.get('exercise', 'pullup') != declared.get('exercise'):
        raise ValueError('Declared exercise disagrees with the review')
    if not isinstance(title, str) or not title.strip() or len(title) > 100:
        raise ValueError('Reference title must be 1-100 characters')
    context = ComparisonContext(source_id=review_folder.name, approved=False, **declared)
    validate_context(context, context, diagnostic=True)
    smoothing = stored_smoothing(review_folder/'pose.npz')
    series = upload_features(review_folder/'pose.npz', context.side, smoothing=smoothing)
    chosen = choose_cycles(series, [_bounds(r) for r in report.get('reps', [])], rep, context, diagnostic=True)
    folder = bundle_path(root, identifier)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/'features.npz').open('xb') as stream:
        np.savez_compressed(stream, seconds=series.seconds, segments=series.segments,
                            values=series.values, confidence=series.confidence,
                            names=series.names, units=series.units)
    data = dict(version=DIAGNOSTIC, id=identifier, title=title.strip(), context=asdict(context),
                **chosen, smoothing=smoothing, features_sha256=digest(folder/'features.npz'),
                provenance=dict(review=review_folder.name, pose_sha256=digest(review_folder/'pose.npz'),
                                model_sha256=report.get('model_sha256')),
                approval_scope='None. Unreviewed clip registered by the local operator for diagnostics only')
    with (folder/'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    return data
