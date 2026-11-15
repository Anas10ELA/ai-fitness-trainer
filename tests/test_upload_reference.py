"""Reference library + uploaded-cycle comparison on synthetic side-view poses."""
from dataclasses import asdict
import json

import numpy as np
import pytest

from offline_analysis.matching import ComparisonContext
from offline_analysis.reference_library import (catalogue, digest, load_reference,
                                                select_reference)
from offline_analysis.upload_reference import (NO_REFERENCE_WARNING, REFERENCE_WARNING,
                                               compare_upload, upload_features)


FPS = 15
BOUNDS = [1.0, 2.0, 2.4, 3.4]          # departure, turn, return, completion
CONTEXT = dict(exercise='pullup', variant='strict_overhand', view='side', side='left', facing='right')


def progress(t):
    """0 at the hang, 1 at the top; smooth so DTW has a real shape to align."""
    a, b, c, d = BOUNDS
    ramp = lambda x: .5 - .5*np.cos(np.pi*np.clip(x, 0, 1))
    return np.where(t < b, ramp((t-a)/(b-a)), 1 - ramp((t-c)/(d-c)))


PERIOD = 3.0                           # start-to-start spacing of repeated cycles


def cycle_bounds(k):
    return [b + PERIOD*k for b in BOUNDS]


def write_pose(path, *, elbow_offset=0., hide_arm=False, drop_frames=(), offsets=None):
    """offsets: one elbow offset (degrees at the top) per consecutive cycle."""
    offsets = np.asarray([elbow_offset] if offsets is None else offsets, float)
    frames = np.arange(int((4.4 + PERIOD*(len(offsets)-1))*FPS) + 1)
    t = frames / FPS
    cycle = np.clip(np.floor((t - BOUNDS[0] + .3) / PERIOD), 0, len(offsets)-1).astype(int)
    p = progress(t - PERIOD*cycle)
    elbow_offset = offsets[cycle]
    kp = np.zeros((len(frames), 17, 2))
    hip = np.column_stack([np.full(len(p), 300.), 400 - 40*p])
    shoulder = hip + [0, -100]
    psi = np.radians(170 - 110*p)                         # upper arm vs. torso
    elbow = shoulder + 60*np.column_stack([np.sin(psi), np.cos(psi)])
    theta = np.radians(170 - 120*p + elbow_offset*p)      # interior elbow angle
    back = (shoulder - elbow) / 60
    rotate = np.column_stack([back[:, 0]*np.cos(theta) - back[:, 1]*np.sin(theta),
                              back[:, 0]*np.sin(theta) + back[:, 1]*np.cos(theta)])
    wrist = elbow + 60*rotate
    knee, ankle = hip + [5, 90], hip + [5, 180]
    for left, right, xy in ((5, 6, shoulder), (7, 8, elbow), (9, 10, wrist),
                            (11, 12, hip), (13, 14, knee), (15, 16, ankle)):
        kp[:, left], kp[:, right] = xy - [3, 0], xy + [3, 0]
    kp[:, :5] = (shoulder + [10, -30])[:, None, :]
    scores = np.full((len(frames), 17), .9)
    if hide_arm:
        scores[:, [7, 9]] = 0.
    keep = ~np.isin(frames, drop_frames)
    np.savez(path, keypoints=kp[keep], scores=scores[keep], frame_ids=frames[keep],
             track_ids=np.zeros(keep.sum(), int))


def register(root, tmp_path, identifier='coach_side_left', **context):
    """Write a bundle directly: registration from reviewed labels is tested elsewhere."""
    pose = tmp_path/f'{identifier}_pose.npz'
    write_pose(pose)
    series = upload_features(pose, 'left')
    folder = root/identifier
    folder.mkdir(parents=True)
    np.savez_compressed(folder/'features.npz', seconds=series.seconds, segments=series.segments,
                        values=series.values, confidence=series.confidence,
                        names=series.names, units=series.units)
    full = asdict(ComparisonContext(source_id='coach_clip', approved=True, reviewer='coach',
                                    version='1', **{**CONTEXT, **context}))
    (folder/'manifest.json').write_text(json.dumps(dict(
        version='reviewed_reference_v1', id=identifier, title='Strict pull-up', context=full,
        bounds=BOUNDS, features_sha256=digest(folder/'features.npz'))), encoding='utf-8')
    return folder


def report():
    rep = dict(number=1, set_id=1, start_sec=1., end_sec=3.4, duration_sec=2.4,
               ascent_sec=1., top_interval_sec=.4, descent_sec=1.)
    return dict(reps=[rep], reference_comparison='not_available', quality_score=None,
                warnings=[NO_REFERENCE_WARNING, 'Other warning.'])


@pytest.fixture
def library(tmp_path):
    root = tmp_path/'library'
    register(root, tmp_path)
    return root


def job(tmp_path, **pose):
    folder = tmp_path/('b'*32)
    folder.mkdir(parents=True)
    write_pose(folder/'pose.npz', **pose)
    return folder


def test_catalogue_lists_only_verifiable_bundles(library, tmp_path):
    (library/'broken').mkdir()
    listed = catalogue(library)
    assert [r['id'] for r in listed['references']] == ['coach_side_left']
    assert listed['unavailable_count'] == 1
    assert listed['references'][0]['context']['approved'] is True
    assert catalogue(tmp_path/'missing') == dict(references=[], unavailable_count=0)


def test_tampered_or_unapproved_reference_is_rejected(library, tmp_path):
    register(library, tmp_path, 'unapproved')
    manifest = library/'unapproved/manifest.json'
    data = json.loads(manifest.read_text())
    data['context']['approved'] = False
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='approved'):
        load_reference('unapproved', library)
    with (library/'coach_side_left/features.npz').open('ab') as stream:
        stream.write(b'x')
    with pytest.raises(ValueError, match='changed after registration'):
        load_reference('coach_side_left', library)
    for name in ('..', 'A', 'a/b', ''):
        with pytest.raises(ValueError):
            load_reference(name, library)


def test_selection_requires_matching_declared_view(library):
    chosen = select_reference('coach_side_left', CONTEXT, library)
    assert chosen['context'] == CONTEXT and len(chosen['manifest_sha256']) == 64
    for key, value in (('side', 'right'), ('facing', 'left'), ('view', 'side_oblique'), ('view', 'front')):
        with pytest.raises(ValueError):
            select_reference('coach_side_left', {**CONTEXT, key: value}, library)


def test_no_selection_keeps_timing_report(tmp_path):
    result = compare_upload(report(), tmp_path, None)
    assert result['reference_comparison'] == 'not_available'
    assert result['reference_details']['status'] == 'not_selected'
    assert 'reference_assessment' not in result['reps'][0]


def test_identical_movement_has_zero_deviation(library, tmp_path):
    original = report()
    result = compare_upload(original, job(tmp_path), select_reference('coach_side_left', CONTEXT, library),
                            root=library)
    assert result['reference_comparison'] == 'compared'
    assert result['reference_details']['compared_cycles'] == 1
    assessment = result['reps'][0]['reference_assessment']
    assert assessment['status'] == 'compared' and assessment['duration_ratio'] == pytest.approx(1)
    assert [p['phase'] for p in assessment['phases']] == ['departure', 'turn', 'return']
    for phase in assessment['phases']:
        for metric in phase['metrics'].values():
            assert metric['status'] == 'measured' and metric['mae'] == pytest.approx(0, abs=1e-6)
    assert result['quality_score'] is None
    assert result['warnings'] == [REFERENCE_WARNING, 'Other warning.']
    assert 'reference_assessment' not in original['reps'][0]       # input not mutated
    json.dumps(result, allow_nan=False)


def test_elbow_offset_is_reported_with_sign(library, tmp_path):
    result = compare_upload(report(), job(tmp_path, elbow_offset=-20.),
                            select_reference('coach_side_left', CONTEXT, library), root=library)
    phases = {p['phase']: p for p in result['reps'][0]['reference_assessment']['phases']}
    assert phases['turn']['metrics']['elbow_deg']['signed_mean'] == pytest.approx(-20, abs=.5)
    assert phases['departure']['metrics']['elbow_deg']['signed_mean'] < -2
    assert abs(phases['turn']['metrics']['hip_deg']['signed_mean']) < 1e-6


def test_missing_arm_abstains_instead_of_scoring(library, tmp_path):
    result = compare_upload(report(), job(tmp_path, hide_arm=True),
                            select_reference('coach_side_left', CONTEXT, library), root=library)
    assert result['reference_comparison'] == 'partial_or_unavailable'
    assessment = result['reps'][0]['reference_assessment']
    assert assessment['status'] != 'compared'
    assert all('metrics' not in p for p in assessment['phases'])
    assert result['warnings'][0] == NO_REFERENCE_WARNING


def test_dropped_frames_inside_cycle_abstain(library, tmp_path):
    result = compare_upload(report(), job(tmp_path, drop_frames=(24, 25)),
                            select_reference('coach_side_left', CONTEXT, library), root=library)
    assert result['reps'][0]['reference_assessment'] == dict(status='unavailable', duration_ratio=None, phases=[])


def test_changed_reference_or_missing_pose_is_unavailable(library, tmp_path):
    selection = select_reference('coach_side_left', CONTEXT, library)
    empty = tmp_path/('c'*32)
    empty.mkdir()
    assert compare_upload(report(), empty, selection, root=library)['reference_comparison'] == 'unavailable'
    stale = dict(selection, manifest_sha256='0'*64)
    result = compare_upload(report(), job(tmp_path), stale, root=library)
    assert result['reference_details']['status'] == 'unavailable'
    assert 'reference_assessment' not in result['reps'][0]


# ---- Upload API wiring -------------------------------------------------

@pytest.fixture
def client(library, tmp_path, monkeypatch):
    import asyncio
    from pathlib import Path
    from fastapi.testclient import TestClient
    from server.review_store import write_status
    from server.upload_api import create_app

    async def launch(*args, **kwargs):
        folder = Path(args[-1])
        class Process:
            returncode = None
            async def wait(self):
                (folder/'report.json').write_text('{"completed_cycles": 0}')
                write_status(folder, status='completed', stage='completed', progress=100)
                self.returncode = 0
                return 0
            def terminate(self):
                self.returncode = -1
        return Process()
    monkeypatch.setattr('server.upload_api.asyncio.create_subprocess_exec', launch)
    storage = tmp_path/'storage'
    with TestClient(create_app(storage, reference_root=library), base_url='http://localhost') as c:
        c.storage = storage
        yield c


def post(client, **params):
    return client.post('/api/reviews', params=params, content=b'\x00\x00\x00\x20ftypisom'+b'0'*32,
                       headers={'x-filename': 'clip.mp4'})


def test_api_lists_registered_references(client):
    listed = client.get('/api/references').json()
    assert [r['id'] for r in listed['references']] == ['coach_side_left']
    assert listed['references'][0]['context']['view'] == 'side'


def test_api_rejects_unknown_or_mismatched_reference_before_storing(client):
    declared = {k: v for k, v in CONTEXT.items() if k != 'exercise'}
    assert post(client, reference='missing', **declared).status_code == 422
    assert post(client, reference='../coach_side_left', **declared).status_code == 422
    assert post(client, reference='coach_side_left', **{**declared, 'side': 'right'}).status_code == 422
    assert post(client, reference='coach_side_left').status_code == 422
    assert not any(client.storage.iterdir())


def test_api_passes_verified_selection_to_worker(client):
    from server.review_store import read_status
    declared = {k: v for k, v in CONTEXT.items() if k != 'exercise'}
    response = post(client, reference='coach_side_left', **declared)
    assert response.status_code == 202
    selection = read_status(client.storage/response.json()['id'])['reference_selection']
    assert selection['id'] == 'coach_side_left' and selection['context'] == CONTEXT
    plain = None
    for _ in range(100):
        plain = post(client)
        if plain.status_code == 202:
            break
        import time; time.sleep(.02)
    assert plain.status_code == 202
    assert read_status(client.storage/plain.json()['id'])['reference_selection'] is None


# ---- Diagnostic (unreviewed) bundles -----------------------------------

def finished_review(tmp_path, name='d'*32, **pose):
    folder = tmp_path/name
    folder.mkdir()
    write_pose(folder/'pose.npz', **pose)
    (folder/'report.json').write_text(json.dumps(dict(report(), exercise='pullup', model_sha256='m')))
    return folder


def test_diagnostic_bundle_is_labelled_everywhere(tmp_path):
    from offline_analysis.upload_reference import DIAGNOSTIC_WARNING, register_diagnostic_from_review
    root = tmp_path/'library'
    data = register_diagnostic_from_review(finished_review(tmp_path), 1, CONTEXT, 'my_clip', ' My clip ', root=root)
    assert data['version'] == 'diagnostic_reference_v1' and data['context']['approved'] is False
    listed = catalogue(root)['references']
    assert [(r['id'], r['mode'], r['title']) for r in listed] == [('my_clip', 'diagnostic_unrated', 'My clip')]
    selection = select_reference('my_clip', CONTEXT, root)
    assert selection['mode'] == 'diagnostic_unrated'
    result = compare_upload(report(), job(tmp_path, elbow_offset=-20.), selection, root=root)
    assert result['reference_comparison'] == 'compared'
    assert result['reference_details']['mode'] == 'diagnostic_unrated'
    assert 'UNREVIEWED' in result['reference_details']['message']
    assert result['reps'][0]['reference_assessment']['mode'] == 'diagnostic_unrated'
    assert result['warnings'] == [NO_REFERENCE_WARNING, 'Other warning.', DIAGNOSTIC_WARNING]
    assert result['quality_score'] is None


def test_approved_bundle_keeps_approved_mode(library, tmp_path):
    selection = select_reference('coach_side_left', CONTEXT, library)
    assert selection['mode'] == 'approved_reference'
    result = compare_upload(report(), job(tmp_path), selection, root=library)
    assert result['reference_details']['mode'] == 'approved_reference'
    assert result['reps'][0]['reference_assessment']['mode'] == 'approved_reference_deviation'


def test_diagnostic_bundle_cannot_claim_approval(tmp_path):
    from offline_analysis.upload_reference import register_diagnostic_from_review
    root = tmp_path/'library'
    register_diagnostic_from_review(finished_review(tmp_path), 1, CONTEXT, 'my_clip', 'My clip', root=root)
    manifest = root/'my_clip/manifest.json'
    data = json.loads(manifest.read_text())
    for change in (dict(approved=True), dict(reviewer='someone')):
        manifest.write_text(json.dumps(dict(data, context=dict(data['context'], **change))))
        with pytest.raises(ValueError, match='cannot claim'):
            load_reference('my_clip', root)
    # Relabelling an unreviewed bundle as reviewed still fails the approval gate.
    manifest.write_text(json.dumps(dict(data, version='reviewed_reference_v1')))
    with pytest.raises(ValueError, match='approved'):
        load_reference('my_clip', root)


def test_diagnostic_registration_refuses_weak_evidence_and_overwrite(tmp_path):
    from offline_analysis.upload_reference import register_diagnostic_from_review
    root = tmp_path/'library'
    hidden = finished_review(tmp_path, 'e'*32, hide_arm=True)
    with pytest.raises(ValueError, match='insufficient evidence'):
        register_diagnostic_from_review(hidden, 1, CONTEXT, 'weak', 'Weak', root=root)
    assert not (root/'weak').exists()
    good = finished_review(tmp_path)
    for rep in (0, 2, '1'):
        with pytest.raises(ValueError, match='out of range'):
            register_diagnostic_from_review(good, rep, CONTEXT, 'x', 'X', root=root)
    with pytest.raises(ValueError):
        register_diagnostic_from_review(good, 1, {**CONTEXT, 'view': 'front'}, 'x', 'X', root=root)
    register_diagnostic_from_review(good, 1, CONTEXT, 'once', 'Once', root=root)
    with pytest.raises(FileExistsError):
        register_diagnostic_from_review(good, 1, CONTEXT, 'once', 'Again', root=root)


# ---- Spread between several reference cycles ---------------------------

REFERENCE_OFFSETS = (0., 4., -4., 2.)


def multi_report(count):
    reps = []
    for k in range(count):
        a, b, c, d = cycle_bounds(k)
        reps.append(dict(number=k+1, set_id=1, start_sec=a, end_sec=d, duration_sec=d-a,
                         ascent_sec=b-a, top_interval_sec=c-b, descent_sec=d-c))
    return dict(exercise='pullup', model_sha256='m', reps=reps, quality_score=None,
                warnings=[NO_REFERENCE_WARNING])


def multi_review(tmp_path, offsets=REFERENCE_OFFSETS, name='f'*32):
    folder = tmp_path/name
    folder.mkdir(parents=True)
    write_pose(folder/'pose.npz', offsets=offsets)
    (folder/'report.json').write_text(json.dumps(multi_report(len(offsets))))
    return folder


def test_spread_needs_three_cycles_and_uses_observed_medoid(tmp_path):
    from offline_analysis.reference_band import build_band
    folder = multi_review(tmp_path)
    series = upload_features(folder/'pose.npz', 'left')
    context = ComparisonContext(source_id='x', **CONTEXT)
    bounds = [cycle_bounds(k) for k in range(4)]
    assert build_band(series, bounds[:2], context, diagnostic=True) is None
    band = build_band(series, bounds, context, diagnostic=True)
    assert band['cycles_used'] == 4 and band['template_cycle'] in (0, 3)   # offsets 0 or +2: the middle
    elbow = band['spread']['turn']['elbow_deg']
    centre = REFERENCE_OFFSETS[band['template_cycle']]
    expected = np.sqrt(np.mean([(o-centre)**2 for o in REFERENCE_OFFSETS if o != centre]))
    assert elbow['status'] == 'measured' and elbow['rms'] == pytest.approx(expected, abs=.3)
    assert not elbow['floor_applied']
    hip = band['spread']['turn']['hip_deg']                 # identical in every cycle
    assert hip['floor_applied'] and hip['sigma'] == 3. and hip['rms'] < 1e-6
    with pytest.raises(ValueError, match='At most'):
        build_band(series, bounds*3, context, diagnostic=True)
    json.dumps(band, allow_nan=False)


def test_multi_cycle_bundle_scales_user_deviation(tmp_path):
    from offline_analysis.upload_reference import register_diagnostic_from_review
    root = tmp_path/'library'
    data = register_diagnostic_from_review(multi_review(tmp_path), [1, 2, 3, 4], CONTEXT, 'set', 'Set', root=root)
    assert data['reference_reps'] == [1, 2, 3, 4] and len(data['cycle_bounds']) == 4
    assert data['bounds'] == data['cycle_bounds'][data['reference_reps'].index(data['reference_rep'])]
    assert catalogue(root)['references'][0]['spread_cycles'] == 4
    selection = select_reference('set', CONTEXT, root)
    centre = REFERENCE_OFFSETS[data['reference_rep']-1]

    far = compare_upload(report(), job(tmp_path, elbow_offset=centre-20.), selection, root=root)
    assert far['reference_details']['spread']['status'] == 'measured'
    turn = {p['phase']: p for p in far['reps'][0]['reference_assessment']['phases']}['turn']['metrics']
    assert turn['elbow_deg']['band'] == 'far_outside_reference_spread'
    assert turn['elbow_deg']['signed_spread_ratio'] < -2
    assert turn['elbow_deg']['spread_ratio'] == pytest.approx(20/turn['elbow_deg']['reference_sigma'], rel=.05)
    assert turn['hip_deg']['band'] == 'within_reference_spread'
    assert far['quality_score'] is None

    near = compare_upload(report(), job(tmp_path/'near', elbow_offset=centre+1.), selection, root=root)
    for phase in near['reps'][0]['reference_assessment']['phases']:
        assert {m['band'] for m in phase['metrics'].values()} == {'within_reference_spread'}
    json.dumps(far, allow_nan=False)


def test_single_cycle_bundle_reports_no_spread(library, tmp_path):
    result = compare_upload(report(), job(tmp_path), select_reference('coach_side_left', CONTEXT, library),
                            root=library)
    assert result['reference_details']['spread'] == dict(
        status='unavailable', reason='fewer_than_three_comparable_reference_cycles')
    metric = result['reps'][0]['reference_assessment']['phases'][0]['metrics']['elbow_deg']
    assert 'band' not in metric and 'spread_ratio' not in metric
    assert catalogue(library)['references'][0]['spread_cycles'] is None


def test_cycle_lists_are_validated(tmp_path):
    from offline_analysis.upload_reference import register_diagnostic_from_review
    root, folder = tmp_path/'library', multi_review(tmp_path)
    for reps in ([1, 1, 2], [], [1, 9], [True, 2, 3]):
        with pytest.raises(ValueError, match='out of range'):
            register_diagnostic_from_review(folder, reps, CONTEXT, 'bad', 'Bad', root=root)
    assert not root.exists() or not any(root.iterdir())


# ---- Per-joint bands for the review video ------------------------------

def banded_selection(tmp_path):
    from offline_analysis.upload_reference import register_diagnostic_from_review
    root = tmp_path/'library'
    data = register_diagnostic_from_review(multi_review(tmp_path), [1, 2, 3, 4], CONTEXT, 'set', 'Set', root=root)
    return root, select_reference('set', CONTEXT, root), REFERENCE_OFFSETS[data['reference_rep']-1]


def test_joint_bands_cover_only_compared_samples(tmp_path):
    root, selection, centre = banded_selection(tmp_path)
    folder = job(tmp_path, elbow_offset=centre-20.)
    result = compare_upload(report(), folder, selection, root=root, overlay_path=folder/'bands.npz')
    details = result['reference_details']['joint_bands']
    assert details['status'] == 'drawn_on_review_video' and details['side'] == 'left'
    with np.load(folder/'bands.npz', allow_pickle=False) as saved:
        seconds, codes, ratios = saved['seconds'], saved['codes'], saved['ratios']
        assert saved['channels'].tolist() == ['elbow_deg', 'shoulder_deg', 'hip_deg']
        assert str(saved['side']) == 'left' and bool(saved['diagnostic'])
    inside = (seconds >= BOUNDS[0] - 1e-9) & (seconds <= BOUNDS[-1] + 1e-9)
    assert (codes[~inside] == -1).all() and np.isnan(ratios[~inside]).all()
    assert (codes[inside] >= 0).all() and details['assessed_samples'] == inside.sum()
    top = (seconds >= BOUNDS[1] + .1) & (seconds <= BOUNDS[2] - .1)
    assert (codes[top, 0] == 2).all()                      # elbow far outside at the top
    assert (codes[inside, 2] == 0).all()                   # hip identical to the reference
    assert codes[np.flatnonzero(inside)[0], 0] == 0        # offset grows from zero at the hang
    with pytest.raises(FileExistsError):                   # never overwrite a stored artifact
        compare_upload(report(), folder, selection, root=root, overlay_path=folder/'bands.npz')


def test_no_joint_bands_without_spread_or_evidence(library, tmp_path):
    folder = job(tmp_path)
    single = compare_upload(report(), folder, select_reference('coach_side_left', CONTEXT, library),
                            root=library, overlay_path=folder/'bands.npz')
    assert single['reference_details']['joint_bands'] == dict(status='unavailable')
    assert not (folder/'bands.npz').exists()
    root, selection, _ = banded_selection(tmp_path/'multi')
    hidden = job(tmp_path/'hidden', hide_arm=True)
    result = compare_upload(report(), hidden, selection, root=root, overlay_path=hidden/'bands.npz')
    assert result['reference_details']['joint_bands'] == dict(status='unavailable')
    assert not (hidden/'bands.npz').exists()


def test_joint_band_drawing_colours_only_assessed_visible_joints():
    from scripts.render_pullup_phase_replay import BAND_COLORS, draw_joint_bands
    kp = np.zeros((17, 2))
    kp[[5, 7, 9, 11, 13]] = [[100, 100], [160, 100], [220, 100], [100, 220], [100, 300]]
    good = np.zeros(17, bool); good[[5, 7, 9, 11, 13]] = True
    canvas = np.zeros((400, 400, 3), np.uint8)
    draw_joint_bands(canvas, kp, good, np.array([2, 0, -1], np.int8), 'left')
    assert tuple(canvas[100, 160]) == BAND_COLORS[2]       # elbow: far outside
    assert tuple(canvas[100, 100]) == BAND_COLORS[0]       # shoulder: within
    assert tuple(canvas[100, 180]) == BAND_COLORS[2]       # forearm half nearest the elbow
    assert not canvas[100, 212].any()                      # far half of the forearm untouched
    assert not canvas[220, 100].any()                      # hip not assessed
    hidden = np.zeros_like(canvas)
    good[7] = False
    draw_joint_bands(hidden, kp, good, np.array([2, -1, -1], np.int8), 'left')
    assert not hidden.any()                                # invisible joint is never drawn


# ---- Back / front camera views (pull-up only) --------------------------

BACK = dict(CONTEXT, view='back', facing='away')


def test_frontal_views_are_pullup_only_and_fix_the_facing():
    from dataclasses import replace
    from offline_analysis.matching import validate_context
    ok = ComparisonContext(source_id='x', **BACK)
    validate_context(ok, ok, diagnostic=True)
    front = replace(ok, view='front', facing='camera')
    validate_context(front, front, diagnostic=True)
    for bad in (replace(ok, facing='left'), replace(ok, facing='camera'), replace(front, facing='away'),
                replace(ok, exercise='pushup'), replace(ok, view='top'),
                ComparisonContext(source_id='x', **dict(CONTEXT, facing='away'))):
        with pytest.raises(ValueError, match='supported view'):
            validate_context(bad, bad, diagnostic=True)
    side = ComparisonContext(source_id='x', **CONTEXT)
    for a, b in ((ok, side), (ok, front), (ok, replace(ok, side='right'))):
        with pytest.raises(ValueError, match='Incompatible reference'):
            validate_context(a, b, diagnostic=True)


def test_back_view_reference_compares_only_with_back_view_uploads(tmp_path):
    from offline_analysis.upload_reference import register_diagnostic_from_review
    root = tmp_path/'library'
    register_diagnostic_from_review(multi_review(tmp_path), [1, 2, 3, 4], BACK, 'behind', 'Behind', root=root)
    assert catalogue(root)['references'][0]['context']['view'] == 'back'
    with pytest.raises(ValueError):
        select_reference('behind', CONTEXT, root)
    selection = select_reference('behind', BACK, root)
    folder = job(tmp_path)
    result = compare_upload(report(), folder, selection, root=root, overlay_path=folder/'bands.npz')
    assert result['reference_comparison'] == 'compared'
    assert result['reference_details']['context']['facing'] == 'away'
    assert result['reference_details']['joint_bands']['status'] == 'drawn_on_review_video'


# ---- Pose smoothing must match between reference and upload ------------

def add_rts(folder, shift=0.):
    """Store two-pass keypoints next to the causal ones (shifted to tell them apart)."""
    with np.load(folder/'pose.npz', allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    data['rts_keypoints'] = data['keypoints'] + np.float64(shift)
    np.savez(folder/'pose.npz', **data)


def test_reference_and_upload_use_the_same_smoothing(tmp_path):
    from offline_analysis.smoothing import CAUSAL, RTS
    from offline_analysis.upload_reference import register_diagnostic_from_review
    root = tmp_path/'library'
    review = multi_review(tmp_path)
    assert register_diagnostic_from_review(review, [1, 2, 3, 4], CONTEXT, 'causal', 'C', root=root)['smoothing'] == CAUSAL
    add_rts(review)
    assert register_diagnostic_from_review(review, [1, 2, 3, 4], CONTEXT, 'twopass', 'T', root=root)['smoothing'] == RTS

    plain = job(tmp_path/'plain')                       # an older upload: causal only
    old = compare_upload(report(), plain, select_reference('twopass', CONTEXT, root), root=root)
    assert old['reference_comparison'] == 'unavailable' # never mix smoothing silently
    ok = compare_upload(report(), plain, select_reference('causal', CONTEXT, root), root=root)
    assert ok['reference_details']['pose_smoothing'] == CAUSAL and ok['reference_comparison'] == 'compared'

    both = job(tmp_path/'both')
    add_rts(both, shift=7.)                             # image shift: features are translation-free
    new = compare_upload(report(), both, select_reference('twopass', CONTEXT, root), root=root)
    assert new['reference_details']['pose_smoothing'] == RTS and new['reference_comparison'] == 'compared'
    with pytest.raises(ValueError, match='Unknown pose smoothing'):
        upload_features(both/'pose.npz', 'left', smoothing='other')

    manifest = root/'twopass/manifest.json'
    data = json.loads(manifest.read_text())
    manifest.write_text(json.dumps(dict(data, smoothing='mystery')))
    with pytest.raises(ValueError, match='Unsupported pose smoothing'):
        load_reference('twopass', root)


def test_add_rts_to_pose_keeps_causal_keypoints_and_cuts_at_gaps(tmp_path):
    from offline_analysis.smoothing import add_rts_to_pose, stored_smoothing, CAUSAL, RTS
    write_pose(tmp_path/'pose.npz', drop_frames=(30, 31))
    with np.load(tmp_path/'pose.npz') as saved:
        pose = {key: saved[key] for key in saved.files}
    assert 'rts_keypoints' not in add_rts_to_pose(pose, cfr_fps=FPS)       # no raw stored: unchanged
    rng = np.random.default_rng(1)
    pose['raw_keypoints'] = pose['keypoints'] + rng.normal(0, 1.5, pose['keypoints'].shape)
    out = add_rts_to_pose(pose, cfr_fps=FPS)
    assert np.array_equal(out['keypoints'], pose['keypoints'])
    clean, noisy, smooth = pose['keypoints'], pose['raw_keypoints'], out['rts_keypoints']
    assert np.abs(smooth - clean).mean() < np.abs(noisy - clean).mean()
    assert smooth.shape == clean.shape and float(out['rts_torso_px']) == pytest.approx(100, abs=3)
    np.savez(tmp_path/'new.npz', **out)
    assert stored_smoothing(tmp_path/'new.npz') == RTS and stored_smoothing(tmp_path/'pose.npz') == CAUSAL
