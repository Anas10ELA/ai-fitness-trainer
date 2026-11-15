import hashlib
import json

import cv2
import numpy as np
import pytest

from scripts.screen_reference_video import screen
from scripts.validate_reference_screening import validate
from scripts.export_reference_previews import export


@pytest.fixture
def screening(tmp_path):
    source = tmp_path/'source.bin'
    source.write_bytes(b'local test source')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    evidence = tmp_path/'evidence'
    evidence.mkdir()
    manifest = dict(source_sha256=digest, nominal_fps=10, frame_count=100,
                    samples=[dict(frame_id=i, decoder_seconds=i/10) for i in (10, 19, 30, 39)])
    data = dict(version='reference_visual_screening_v1', frame_convention='zero_based_half_open',
                source_group='fixture_source',
                source_path=str(source), source_sha256=digest, nominal_fps=10, frame_count=100,
                coach_approved=False, training_eligible=False, evidence_root='evidence',
                evidence_manifests=['manifest.json'], segments=[
                    dict(id='a', frames=[10, 20], proposed_form_label='incorrect', error_types_confirmed=[]),
                    dict(id='b', frames=[30, 40], proposed_form_label='uncertain', error_types_confirmed=[]),
                ])
    return tmp_path, data, manifest


def run_validation(fixture, *, verify_source=False):
    root, data, manifest = fixture
    recipe = root/'recipe.json'
    recipe.write_text(json.dumps(data), encoding='utf-8')
    (root/'evidence'/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return validate(recipe, root=root, verify_source=verify_source)


def test_valid_screening_is_review_only_and_uses_half_open_windows(screening):
    result = run_validation(screening, verify_source=True)
    assert result['inspected_samples'] == result['distinct_sampled_frames'] == 4
    assert result['windows'][0]['start_sec'] == 1
    assert result['windows'][0]['end_sec_exclusive'] == pytest.approx(2)
    assert result['label_counts'] == {'incorrect': 1, 'uncertain': 1}
    assert result['training_eligible'] is result['coach_approved'] is False


@pytest.mark.parametrize('field', ['coach_approved', 'training_eligible'])
def test_approval_cannot_be_assigned_by_screening(screening, field):
    screening[1][field] = True
    with pytest.raises(ValueError, match='review-only'):
        run_validation(screening)


@pytest.mark.parametrize('failure', ['overlap', 'duplicate', 'unobserved', 'out_of_bounds', 'boolean'])
def test_invalid_window_fails(screening, failure):
    segment = screening[1]['segments'][1]
    if failure == 'duplicate':
        segment['id'] = 'a'
    else:
        segment['frames'] = {'overlap': [19, 40], 'unobserved': [31, 40],
                             'out_of_bounds': [30, 101], 'boolean': [True, 40]}[failure]
    with pytest.raises(ValueError, match='window'):
        run_validation(screening)


@pytest.mark.parametrize('failure', ['label', 'confirmed'])
def test_invalid_labels_fail(screening, failure):
    segment = screening[1]['segments'][0]
    if failure == 'label':
        segment['proposed_form_label'] = 'perfect'
    else:
        segment['error_types_confirmed'] = ['invented_error']
    with pytest.raises(ValueError):
        run_validation(screening)


@pytest.mark.parametrize('field,value', [('source_sha256', 'wrong'), ('nominal_fps', 30), ('frame_count', 99)])
def test_evidence_must_match_source(screening, field, value):
    screening[2][field] = value
    with pytest.raises(ValueError, match='another video'):
        run_validation(screening)


@pytest.mark.parametrize('fps', [0, -1, float('nan'), float('inf'), True])
def test_invalid_fps_fails(screening, fps):
    screening[1]['nominal_fps'] = fps
    with pytest.raises(ValueError, match='FPS'):
        run_validation(screening)


@pytest.mark.parametrize('failure', ['nan', 'negative', 'reversed', 'conflicting'])
def test_corrupt_timestamps_fail(screening, failure):
    samples = screening[2]['samples']
    if failure == 'conflicting':
        samples.append(dict(frame_id=10, decoder_seconds=1.1))
    else:
        samples[1]['decoder_seconds'] = {'nan': float('nan'), 'negative': -1, 'reversed': .5}[failure]
    with pytest.raises(ValueError):
        run_validation(screening)


@pytest.mark.parametrize('field,value', [('evidence_root', '..'), ('evidence_manifests', ['../manifest.json'])])
def test_evidence_path_cannot_escape(screening, field, value):
    screening[1][field] = value
    with pytest.raises(ValueError, match='escaped'):
        run_validation(screening)


def test_source_hash_detects_changed_file(screening):
    (screening[0]/'source.bin').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Source video changed'):
        run_validation(screening, verify_source=True)


def test_overlapping_sampling_does_not_inflate_distinct_frames(screening):
    screening[2]['samples'].append(dict(frame_id=10, decoder_seconds=1))
    result = run_validation(screening)
    assert result['inspected_samples'] == 5
    assert result['distinct_sampled_frames'] == 4


@pytest.fixture
def video(tmp_path):
    path = tmp_path/'test.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (80, 60))
    assert writer.isOpened()
    for i in range(20):
        writer.write(np.full((60, 80, 3), 20+i*10, np.uint8))
    writer.release()
    return path


def test_contact_sheet_preserves_source_and_refuses_overwrite(video, tmp_path):
    before = video.read_bytes()
    output = tmp_path/'sheets'
    result = screen(video, output, start=0, stop=2, step=.5)
    manifest = json.loads((output/'manifest.json').read_text())
    assert result['samples'] == 4
    assert [s['frame_id'] for s in manifest['samples']] == [0, 5, 10, 15]
    assert manifest['labels_created'] is False
    assert result['source_sha256'] == hashlib.sha256(before).hexdigest()
    assert video.read_bytes() == before
    assert cv2.imread(str(output/'sheet_00.jpg')).std() > 0
    with pytest.raises(FileExistsError):
        screen(video, output)


@pytest.mark.parametrize('args', [dict(step=0), dict(step=1e-300), dict(start=-1),
                                 dict(stop=3), dict(start=1, stop=1), dict(step=float('nan'))])
def test_invalid_sampling_creates_no_output(video, tmp_path, args):
    output = tmp_path/'sheets'
    with pytest.raises(ValueError):
        screen(video, output, **args)
    assert not output.exists()


@pytest.mark.parametrize('ids', [[], ['unknown'], ['a', 'a'], ['../a']])
def test_preview_requires_known_unique_ids(screening, ids):
    run_validation(screening)
    root = screening[0]
    with pytest.raises(ValueError, match='identifiers'):
        export(root/'recipe.json', root/'previews', ids, root=root)
    assert not (root/'previews').exists()


def test_preview_refuses_overwrite(screening):
    run_validation(screening)
    root = screening[0]
    (root/'previews').mkdir()
    with pytest.raises(FileExistsError):
        export(root/'recipe.json', root/'previews', ['a'], root=root)


def test_preview_exports_exact_source_frame_interval(screening, video):
    root, data, manifest = screening
    before = video.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    data.update(source_path=str(video), source_sha256=digest, frame_count=20)
    data['segments'] = data['segments'][:1]
    manifest.update(source_sha256=digest, frame_count=20)
    manifest['samples'] = manifest['samples'][:2]
    run_validation(screening)
    result = export(root/'recipe.json', root/'previews', ['a'], root=root)
    assert result['previews'] == 1
    metadata = json.loads((root/'previews'/'manifest.json').read_text())
    assert metadata['audio_included'] is metadata['training_eligible'] is metadata['coach_approved'] is False
    assert metadata['clips'][0]['source_frames'] == [10, 20]
    assert metadata['clips'][0]['frame_count'] == 10
    snapshot = (root/'previews'/'screening_snapshot.json').read_bytes()
    assert hashlib.sha256(snapshot).hexdigest() == metadata['recipe_sha256']
    cap = cv2.VideoCapture(str(root/'previews'/'a.mp4'))
    try:
        ok, frame = cap.read()
        assert ok and float(frame.mean()) == pytest.approx(120, abs=5)
    finally:
        cap.release()
    assert video.read_bytes() == before
