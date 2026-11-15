"""Local operator-managed reference bundles; no approval endpoint for uploads."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from offline_analysis.features import FeatureSeries
from offline_analysis.matching import ComparisonContext, compare_repetition, validate_context
from offline_analysis.reference_band import build_band


LIBRARY = Path(__file__).resolve().parents[1]/'results/reference_library'
REVIEWED, DIAGNOSTIC = 'reviewed_reference_v1', 'diagnostic_reference_v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bundle_path(root, identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', identifier):
        raise ValueError('Invalid reference identifier')
    root = Path(root).resolve()
    folder = (root/identifier).resolve()
    if folder.parent != root:
        raise ValueError('Reference path escaped library')
    return folder


def load_reference(identifier, root=LIBRARY):
    folder = bundle_path(root, identifier)
    for name in ('manifest.json', 'features.npz'):
        if (folder/name).resolve().parent != folder:
            raise ValueError('Reference file escaped its bundle')
    data = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if data['version'] not in (REVIEWED, DIAGNOSTIC) or data['id'] != identifier:
        raise ValueError('Unsupported reference manifest')
    # The mode comes from the manifest version only, never from a free field.
    diagnostic = data['diagnostic'] = data['version'] == DIAGNOSTIC
    if data.setdefault('smoothing', 'causal_kalman') not in ('causal_kalman', 'rts_v1'):
        raise ValueError('Unsupported pose smoothing in reference manifest')
    context = ComparisonContext(**data['context'])
    if diagnostic and (context.approved or context.reviewer):
        raise ValueError('A diagnostic bundle cannot claim approval or a reviewer')
    validate_context(context, context, diagnostic=diagnostic)
    if digest(folder/'features.npz') != data['features_sha256']:
        raise ValueError('Reference data changed after registration')
    with np.load(folder/'features.npz', allow_pickle=False) as saved:
        series = FeatureSeries(saved['seconds'], saved['segments'], saved['values'], saved['confidence'],
                               tuple(saved['names'].tolist()), tuple(saved['units'].tolist()))
    # Validate the selected reference phase intervals and feature contract.
    # The spread is always recomputed from the stored cycles, never trusted from
    # the manifest, so it cannot drift from the feature data it describes.
    cycles = data.get('cycle_bounds') or [data['bounds']]
    data['band'] = build_band(series, cycles, context, diagnostic=diagnostic)
    if data['band']:
        data['bounds'] = cycles[data['band']['template_cycle']]
    checked = compare_repetition(series, series, data['bounds'], data['bounds'], context, context,
                                 diagnostic=diagnostic)
    if checked['status'] != 'compared':
        raise ValueError('Reference cannot be aligned reliably across all phases')
    return data, context, series, digest(folder/'manifest.json')


def choose_cycles(series, available_bounds, rep, context, *, diagnostic):
    """rep: one 1-based cycle number or several. Returns manifest cycle fields."""
    reps = [rep] if isinstance(rep, int) and not isinstance(rep, bool) else list(rep)
    if (not reps or len(set(reps)) != len(reps) or isinstance(rep, str)
            or any(not isinstance(r, int) or isinstance(r, bool) or not 1 <= r <= len(available_bounds)
                   for r in reps)):
        raise ValueError('Reference cycle is out of range')
    cycles = [list(available_bounds[r-1]) for r in reps]
    for r, bounds in zip(reps, cycles):
        checked = compare_repetition(series, series, bounds, bounds, context, context, diagnostic=diagnostic)
        if checked['status'] != 'compared':
            reasons = ', '.join(f"{p['phase']}: {p['status']}" for p in checked['phases'] if p['status'] != 'matched')
            raise ValueError(f'Cycle {r} has insufficient evidence in one or more phases ({reasons})')
    band = build_band(series, cycles, context, diagnostic=diagnostic)
    template = band['template_cycle'] if band else 0
    return dict(bounds=cycles[template], cycle_bounds=cycles, reference_rep=reps[template], reference_reps=reps)


def mode_of(data):
    return 'diagnostic_unrated' if data['diagnostic'] else 'approved_reference'


def catalogue(root=LIBRARY):
    references, unavailable = [], 0
    if Path(root).exists():
        for folder in sorted(Path(root).iterdir()):
            if not folder.is_dir():
                continue
            try:
                data, context, _, fingerprint = load_reference(folder.name, root)
                references.append(dict(id=folder.name, title=data['title'], context=asdict(context),
                                       mode=mode_of(data), manifest_sha256=fingerprint,
                                       spread_cycles=data['band']['cycles_used'] if data['band'] else None))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                # RuntimeError: optional DTW dependency missing; list nothing unverifiable.
                unavailable += 1
    return dict(references=references, unavailable_count=unavailable)


def select_reference(identifier, context_data, root=LIBRARY):
    data, reference, _, fingerprint = load_reference(identifier, root)
    user = ComparisonContext(source_id='uploaded_video', **context_data)
    validate_context(user, reference, diagnostic=data['diagnostic'])
    return dict(id=identifier, context=context_data, mode=mode_of(data), manifest_sha256=fingerprint)


def register_reference(normalized, labels, context_path, identifier, title, *, rep=1, root=LIBRARY):
    from scripts.compare_offline_reps import load_reviewed
    context = ComparisonContext(**json.loads(Path(context_path).read_text(encoding='utf-8')))
    validate_context(context, context, diagnostic=False)
    series, info = load_reviewed(normalized, labels, context)
    if not info['coach_approved']:
        raise ValueError('Reference labels require explicit coach approval; registration does not grant it')
    if not isinstance(title, str) or not title.strip() or len(title) > 100:
        raise ValueError('Reference title must be 1-100 characters')
    chosen = choose_cycles(series, [r['boundaries_seconds'] for r in info['reps']], rep, context,
                           diagnostic=False)
    folder = bundle_path(root, identifier)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/'features.npz').open('xb') as stream:
        np.savez_compressed(stream, seconds=series.seconds, segments=series.segments,
                            values=series.values, confidence=series.confidence,
                            names=series.names, units=series.units)
    data = dict(version='reviewed_reference_v1', id=identifier, title=title.strip(),
                context=asdict(context), **chosen,
                features_sha256=digest(folder/'features.npz'),
                provenance={name:dict(path=str(Path(path).resolve()), sha256=digest(path))
                            for name, path in [('normalized', normalized), ('labels', labels),
                                               ('context', context_path)]},
                approval_scope='Local operator attestation, not credential verification or a signed authority')
    with (folder/'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    return data
