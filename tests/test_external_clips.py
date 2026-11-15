"""External clips: licence gate, review gate, channel grouping. Fully offline."""
import io
import json

import numpy as np
import pytest

from offline_analysis import external_clips as ec


class FakeAPI:
    """Stands in for urllib.request.urlopen against the YouTube Data API."""
    def __init__(self, items):
        self.items, self.requests = items, []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        ids = request.full_url.split('id=')[1].split('&')[0].replace('%2C', ',').split(',')
        body = json.dumps(dict(items=[self.items[i] for i in ids if i in self.items])).encode()
        return io.BytesIO(body)


def item(vid, licence, channel='UCabc'):
    return dict(id=vid, status=dict(license=licence), contentDetails=dict(duration='PT45S'),
                snippet=dict(title=f'Squat {vid}', channelId=channel, channelTitle='Coach', publishedAt='2024-01-01T00:00:00Z'))


@pytest.mark.parametrize('url', ['https://www.youtube.com/watch?v=abcdefghijk&t=10s', 'https://youtu.be/abcdefghijk',
                                 'https://youtube.com/shorts/abcdefghijk', 'abcdefghijk'])
def test_video_id_from_common_url_forms(url):
    assert ec.video_id(url) == 'abcdefghijk'


def test_bad_urls_and_values_are_refused():
    with pytest.raises(ValueError):
        ec.video_id('https://example.com/watch?v=short')
    registry = ec.load('missing.json')
    with pytest.raises(ValueError):
        ec.add(registry, 'abcdefghijk', exercise='deadlift', view='side')


def test_only_creative_commons_passes_and_key_stays_out_of_the_url():
    registry = dict(version='external_clips_v1', videos={})
    for vid in ('ccccccccccc', 'sssssssssss', 'nnnnnnnnnnn'):
        ec.add(registry, vid, exercise='squat', view='side')
    api = FakeAPI({'ccccccccccc': item('ccccccccccc', 'creativeCommon'), 'sssssssssss': item('sssssssssss', 'youtube')})
    result = ec.verify(registry, 'SECRET-KEY', opener=api)
    assert result == {'ccccccccccc': 'cc_by_verified', 'sssssssssss': 'refused_standard_licence', 'nnnnnnnnnnn': 'not_found'}
    request = api.requests[0]
    assert 'SECRET-KEY' not in request.full_url and request.get_header('X-goog-api-key') == 'SECRET-KEY'
    assert 'SECRET-KEY' not in json.dumps(registry)                        # never stored
    assert ec.importable(registry['videos']['ccccccccccc'])
    assert not ec.importable(registry['videos']['sssssssssss'])
    assert 'CC BY' in registry['videos']['ccccccccccc']['attribution']
    assert ec.verify(registry, 'SECRET-KEY', opener=api) == {}              # already checked: no new request
    assert len(api.requests) == 1


def test_verify_without_a_key_stops_cleanly(monkeypatch):
    monkeypatch.delenv(ec.API_KEY_ENV, raising=False)
    with pytest.raises(SystemExit, match='YOUTUBE_API_KEY'):
        ec.verify(dict(videos={}))


def test_review_gate_and_channel_grouping():
    registry = dict(version='external_clips_v1', videos={})
    entry = ec.add(registry, 'ccccccccccc', exercise='squat', view='side')
    ec.verify(registry, 'k', opener=FakeAPI({'ccccccccccc': item('ccccccccccc', 'creativeCommon', 'UCcreator')}))
    meta = ec.clip_meta(entry, start=12.0, end=40.5, source_sha256='0' * 64, exercise='squat')
    assert meta['id'] == 'yt_ccccccccccc_00120_00405' and meta['label'] == 'pending'
    assert meta['subject'] == 'yt:UCcreator'                                 # one channel = one group
    meta['pose'] = 'available'
    assert not ec.usable(meta)                                               # pending never counts
    with pytest.raises(ValueError, match='reviewer'):
        ec.review(meta, label='good', reviewer=' ')
    reviewed = ec.review(meta, label='good', reviewer='Anas', exclude_reps=[3, 3, 7])
    assert ec.usable(reviewed) and reviewed['review']['excluded_reps'] == [3, 7]
    assert not ec.usable(ec.review(meta, label='rejected', reviewer='Anas'))
    unlicensed = dict(meta, licence=dict(status='refused_standard_licence'))
    with pytest.raises(ValueError, match='Licence'):
        ec.review(unlicensed, label='good', reviewer='Anas')
    assert ec.usable(dict(label='bad', pose='available', source='mendeley_v3'))   # dataset labels count


def test_own_recordings_need_consent():
    registry = dict(version='external_clips_v1', videos={})
    with pytest.raises(ValueError, match='consent'):
        ec.add_own(registry, 'anas_squat1', exercise='squat', view='side', consent='ok')
    entry = ec.add_own(registry, 'anas_squat1', exercise='squat', view='side',
                       consent='Anas agreed on 2026-11-10 to use this recording for evaluation')
    assert ec.importable(entry) and entry['channel_id'] == 'own:anas'
    meta = ec.clip_meta(entry, start=0, end=30, source_sha256='1' * 64, exercise='squat')
    assert meta['id'] == 'own_anas_squat1_00000_00300' and meta['subject'] == 'own:anas'


def test_cli_refuses_import_before_licence_and_status_lists_next_step(tmp_path, monkeypatch, capsys):
    from scripts import youtube_cc
    monkeypatch.setattr(ec, 'REGISTRY', tmp_path/'registry.json')
    youtube_cc.main(['add', '--exercise', 'squat', '--view', 'side', 'https://youtu.be/ccccccccccc'])
    video = tmp_path/'clip.mp4'
    video.write_bytes(b'not used')
    with pytest.raises(SystemExit, match='Not importable'):
        youtube_cc.main(['import', '--id', 'ccccccccccc', '--file', str(video), '--start', '0', '--end', '10'])
    youtube_cc.main(['status'])
    assert 'next: verify licence' in capsys.readouterr().out


def test_cli_import_and_review_write_a_pending_then_reviewed_clip(tmp_path, monkeypatch, capsys):
    from scripts import youtube_cc
    monkeypatch.setattr(ec, 'REGISTRY', tmp_path/'registry.json')
    monkeypatch.setattr(youtube_cc, 'DATASET', tmp_path/'dataset')
    monkeypatch.setattr(youtube_cc, 'RAW', tmp_path/'raw')
    youtube_cc.main(['own', '--name', 'anas_squat1', '--exercise', 'squat', '--view', 'side',
                     '--consent', 'Anas agreed on 2026-11-10 to use this recording for evaluation'])
    monkeypatch.setattr(youtube_cc, 'trim_and_normalize', lambda source, folder, start, end: 450)
    monkeypatch.setattr(youtube_cc, 'extract', lambda folder, exercise: True)
    monkeypatch.setattr(youtube_cc, 'analyse', lambda folder, exercise, view: dict(
        reps=[dict(start_sec=1., end_sec=2.)] * 4, view='side', shoulder_ratio=.1))
    monkeypatch.setattr(youtube_cc, 'review_sheet', lambda folder, reps, path: True)
    video = tmp_path/'my.mp4'
    video.write_bytes(b'video bytes')
    capsys.readouterr()                                  # drop the 'added ...' line from the own command
    youtube_cc.main(['import', '--id', 'own_anas_squat1', '--file', str(video), '--start', '0', '--end', '30'])
    out = json.loads(capsys.readouterr().out)
    assert out['label'] == 'pending' and out['detected_reps'] == 4
    clip = tmp_path/'dataset/squat'/out['clip']
    with pytest.raises(SystemExit, match='already imported'):
        youtube_cc.main(['import', '--id', 'own_anas_squat1', '--file', str(video), '--start', '0', '--end', '30'])
    youtube_cc.main(['review', '--clip', out['clip'], '--label', 'good', '--reviewer', 'Anas', '--exclude-reps', '2'])
    meta = json.loads((clip/'meta.json').read_text())
    assert meta['label'] == 'good' and meta['review']['excluded_reps'] == [2] and ec.usable(meta)
    assert (tmp_path/'raw/own_anas_squat1.mp4').read_bytes() == b'video bytes'


def test_owner_decision_is_recorded_as_such_and_marks_no_redistribution():
    registry = dict(version='external_clips_v1', videos={})
    with pytest.raises(ValueError, match='decision'):
        ec.owner_decision(registry, 'IODxDxX7oi4', exercise='pushup', view='side', decision='ok')
    entry = ec.owner_decision(registry, 'IODxDxX7oi4', exercise='pushup', view='side',
                              decision='Owner decided on 2026-11-11 to use it for private model development')
    entry['channel_id'] = 'name:Calisthenicmovement'
    assert ec.importable(entry) and entry['licence']['status'] == 'standard_licence_owner_decision'
    meta = ec.clip_meta(entry, start=185, end=194, source_sha256='2' * 64, exercise='pushup')
    assert meta['redistribution'] == 'not_allowed' and meta['subject'] == 'yt:name:Calisthenicmovement'
    assert ec.review(meta, label='good', reviewer='on-screen markers')['label'] == 'good'
