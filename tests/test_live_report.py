"""Live report: per-rep history, the camera-window panel, and the saved session report."""
import json

import numpy as np

from live_form import LiveFormCoach
from live_report import draw_panel, entry_text, save_report
from tests.test_live_form import feed, norms_file, stream


def coach_with_reps(tmp_path):
    coach = LiveFormCoach('pushup', norms_path=norms_file(tmp_path), segment_every=1)
    feed(coach, stream([(76., .01), (125., .01), (76., .12), (76., .01)]))
    return coach


def test_history_and_summary_follow_the_verdicts(tmp_path):
    coach = coach_with_reps(tmp_path)
    s = coach.summary()
    assert [e['rep'] for e in s['reps_detail']] == [1, 2, 3, 4]
    assert s['reps'] == 4 and s['judged'] == 4 and s['within_correct_range'] == 2 and s['with_issues'] == 2
    assert s['issue_counts'] == {'depth': 1, 'hip_sag': 1}
    assert s['issue_labels']['hip_sag'] == 'hips sagging'
    assert all(e['at_sec'] > 0 for e in s['reps_detail'])
    coach.reset()
    assert coach.summary()['reps_detail'] == []


def test_panel_draws_and_texts_match_verdicts(tmp_path):
    coach = coach_with_reps(tmp_path)
    frame = np.zeros((480, 640, 3), np.uint8)
    draw_panel(frame, coach)
    assert frame[80:200, 8:330].any()                                  # something was drawn on the left
    assert not frame[300:, 400:].any()                                 # and nowhere else
    texts = [entry_text(e)[0] for e in coach.summary()['reps_detail']]
    assert texts == ['Good form', 'Not deep enough', 'Hips sagging', 'Good form']
    blank = np.zeros((480, 640, 3), np.uint8)
    draw_panel(blank, LiveFormCoach('squat'))                          # not enabled: nothing drawn
    assert not blank.any()


def test_report_is_saved_without_overwriting_and_only_with_reps(tmp_path):
    coach = coach_with_reps(tmp_path)
    started = 1_700_000_000.
    first = save_report(coach, started, root=tmp_path/'reports')
    second = save_report(coach, started, root=tmp_path/'reports')
    assert first != second and first.exists() and second.exists()
    report = json.loads((first/'report.json').read_text(encoding='utf-8'))
    assert report['reps'] == 4 and report['with_issues'] == 2 and 'no video' in report['stored']
    page = (first/'report.html').read_text(encoding='utf-8')
    assert 'Not deep enough' in page and 'Hips sagging' in page and '<title>Live session report</title>' in page
    empty = LiveFormCoach('pushup', norms_path=norms_file(tmp_path))
    assert save_report(empty, started, root=tmp_path/'reports') is None


def test_server_session_summary_carries_the_form_report(tmp_path):
    import time
    from types import SimpleNamespace
    from server.session_manager import Session
    from tracker import PersonTracker
    session = Session.__new__(Session)
    session.session_id, session.exercise, session.reps, session.hold_seconds = 's1', SimpleNamespace(value='pushup'), 4, 0.
    session.start_time, session.tracker = time.time(), PersonTracker()
    session.live_form = coach_with_reps(tmp_path)
    summary = session.summary()
    assert summary['form_report']['with_issues'] == 2 and len(summary['form_report']['reps_detail']) == 4
    session.live_form = LiveFormCoach('squat')
    assert session.summary()['form_report'] is None
    from server.schemas import SessionEndResponse
    SessionEndResponse(**session.summary(), message='ok')                 # the API schema accepts it
