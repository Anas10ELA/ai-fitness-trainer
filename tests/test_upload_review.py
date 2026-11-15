import asyncio
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.review_store import job_path, read_status, write_status
from server.upload_api import create_app
from scripts.review_uploaded_video import build_report, normalize
from voice_coach import VoiceCoach


@pytest.fixture
def client(tmp_path, monkeypatch):
    async def launch(*args, **kwargs):
        folder = Path(args[-1])
        class Process:
            returncode = None
            async def wait(self):
                await asyncio.sleep(.08)
                (folder/'report.json').write_text('{"completed_cycles": 0}')
                (folder/'review.mp4').write_bytes(b'test-video')
                write_status(folder, status='completed', stage='completed', progress=100)
                self.returncode = 0
                return 0
            def terminate(self):
                self.returncode = -1
            def kill(self):
                self.returncode = -1
        return Process()
    monkeypatch.setattr('server.upload_api.asyncio.create_subprocess_exec', launch)
    with TestClient(create_app(tmp_path), base_url='http://localhost') as c:
        yield c


def upload(client, **kwargs):
    return client.post('/api/reviews', content=b'\x00\x00\x00\x20ftypisom'+b'0'*32,
                       headers={'x-filename': 'clip.mp4'}, **kwargs)


def completed(client, identifier):
    for _ in range(40):
        response = client.get('/api/reviews/'+identifier)
        if response.json()['status']=='completed':
            return response.json()
        time.sleep(.02)
    pytest.fail('Worker did not complete')


def test_upload_status_artifact_and_delete(client):
    r=upload(client); assert r.status_code==202
    identifier=r.json()['id']
    data=completed(client, identifier)
    assert data['report']['completed_cycles']==0
    downloaded=client.get(f'/api/reviews/{identifier}/files/report').json()
    assert downloaded==data['report']
    assert client.get(f'/api/reviews/{identifier}/files/video').content==b'test-video'
    assert client.get(f'/api/reviews/{identifier}/files/source').status_code==404
    assert client.delete('/api/reviews/'+identifier).status_code==200
    assert client.get('/api/reviews/'+identifier).status_code==404


def test_rejects_wrong_container(client):
    r=client.post('/api/reviews', content=b'not a video at all', headers={'x-filename':'x.mp4'})
    assert r.status_code==415


def test_rejects_extension(client):
    assert client.post('/api/reviews', content=b'video', headers={'x-filename':'x.exe'}).status_code==415


def test_rejects_size_before_worker(client):
    assert client.post('/api/reviews', content=b'x', headers={'content-length':str(129*1024**2)}).status_code==413


def test_invalid_exercise_and_rotation(client):
    assert client.post('/api/reviews?exercise=lunge', content=b'video').status_code==422
    assert client.post('/api/reviews?rotation=999', content=b'video').status_code==422


def test_cross_origin_blocked(client):
    assert client.get('/api/health', headers={'origin':'https://unrelated.example'}).status_code==403
    assert client.get('/api/health', headers={'origin':'http://localhost'}).status_code==200


def test_untrusted_host_blocked(client):
    assert client.get('/api/health', headers={'host':'unrelated.example'}).status_code==400


def test_storage_path_traversal(tmp_path):
    for name in ('..', '../other', 'a'*31, 'A'*32, '/tmp/x'):
        with pytest.raises(ValueError):
            job_path(tmp_path,name)


def test_busy_worker_rejects_second_job_and_delete(client):
    r=upload(client); identifier=r.json()['id']
    assert upload(client).status_code==409
    assert client.delete('/api/reviews/'+identifier).status_code==409
    completed(client,identifier)


def test_interrupted_job_marked_failed_on_start(tmp_path):
    folder=job_path(tmp_path,'a'*32);folder.mkdir()
    write_status(folder,status='processing',stage='tracking_movement')
    with TestClient(create_app(tmp_path),base_url='http://localhost') as c:
        r=c.get('/api/reviews/'+'a'*32)
        assert r.json()['status']=='failed'
        assert r.json()['stage']=='interrupted'


def test_file_name_is_display_only(client):
    r=client.post('/api/reviews',content=b'1234ftypisom'+b'0'*32,
                  headers={'x-filename':'..%2F..%2Fclip.mp4'})
    data=completed(client,r.json()['id'])
    assert data['filename']=='clip.mp4'


def test_report_never_invents_quality(tmp_path):
    np.savez(tmp_path/'sessions.npz',predicted_rep_seconds=[[1.,2.,2.5,4.]],
             predicted_rep_rows=[[0,1,2,3]],set_ids=[1,1,1,1])
    result=build_report(tmp_path,{'pose_coverage':.8,'model_sha256':'test'},
                         {'events':[],'rejected_cycles':[]})
    assert result['quality_score'] is None
    assert result['reps'][0]['quality_status']=='not_assessed'
    assert result['reps'][0]['duration_sec']==3
    assert result['reps'][0]['ascent_sec']==1
    assert not result['audio_ready']
    assert result['assessment_status']=='timing_only'
    assert len(result['summary'].split()) < 45


def test_no_cycles_does_not_claim_no_exercise(tmp_path):
    np.savez(tmp_path/'sessions.npz',predicted_rep_seconds=np.empty((0,4)),
             predicted_rep_rows=np.empty((0,4),int),set_ids=[])
    result=build_report(tmp_path,{'pose_coverage':.1,'model_sha256':'test'},
                         {'events':[],'rejected_cycles':[]})
    assert result['average_cycle_sec'] is None
    assert 'does not mean' in result['summary']
    assert result['assessment_status']=='insufficient_evidence'
    assert 'voice_script' not in result


def test_invalid_video_fails_before_transcode(tmp_path):
    source=tmp_path/'source.mp4';source.write_bytes(b'not a real video')
    with pytest.raises(ValueError,match='could not be read'):
        normalize(source,tmp_path/'out.mp4','auto')


def test_local_voice_is_explicit_and_does_not_use_network(tmp_path,monkeypatch):
    coach=VoiceCoach(SimpleNamespace(voice_language='en-US'))
    called=[]
    monkeypatch.setattr(coach,'_generate_windows_sapi_audio',lambda text,path: called.append(text))
    monkeypatch.setattr(coach,'_generate_openai_audio',lambda **kwargs: pytest.fail('No external provider allowed'))
    coach.write_local_summary('A measured summary.',tmp_path/'coach.wav')
    assert called==['A measured summary.']
    with pytest.raises(ValueError):coach.write_local_summary('',tmp_path/'empty.wav')


def test_pushup_is_accepted_and_recorded(client):
    r=client.post('/api/reviews?exercise=pushup', content=b'\x00\x00\x00\x20ftypisom'+b'0'*32,
                  headers={'x-filename':'pushups.mp4'})
    assert r.status_code==202
    assert completed(client, r.json()['id'])['exercise']=='pushup'
    assert client.get('/api/health').json()['exercises']==['pullup','pushup','squat']


def test_pushup_report_uses_neutral_phase_keys(tmp_path):
    np.savez(tmp_path/'sessions.npz',predicted_rep_seconds=[[1.,1.5,1.9,2.6]],
             predicted_rep_rows=[[0,1,2,3]],set_ids=[1,1,1,1])
    result=build_report(tmp_path,{'pose_coverage':.9,'model_sha256':'x'},
                         {'events':[],'rejected_cycles':[]},'pushup')
    rep=result['reps'][0]
    assert result['exercise']=='pushup' and result['phase_labels']==['Descent','Bottom interval','Ascent']
    assert rep['departure_sec']==pytest.approx(.5) and rep['turn_sec']==pytest.approx(.4)
    assert rep['return_sec']==pytest.approx(.7)
    assert 'ascent_sec' not in rep            # would mean the wrong phase for a push-up
    assert result['quality_score'] is None
    pull=build_report(tmp_path,{'pose_coverage':.9,'model_sha256':'x'},{'events':[],'rejected_cycles':[]})
    assert pull['reps'][0]['ascent_sec']==pull['reps'][0]['departure_sec']
    assert pull['phase_labels']==['Ascent','Top interval','Descent']