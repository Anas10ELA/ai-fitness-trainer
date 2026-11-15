"""Live report for the desktop app: a per-rep panel on the camera window, and a session
report (JSON + HTML) written when the session ends (Esc), is reset (R) or switches exercise (M).

The report holds the verdicts and numbers only: no video, no images, no keypoints.
"""
from __future__ import annotations

import html
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT/'results/live_sessions'

GREEN, RED, GREY, WHITE = (80, 200, 80), (60, 60, 230), (150, 150, 150), (235, 235, 235)
SHORT = {'depth': 'Not deep enough', 'lockout': 'Arms not straight', 'hip_sag': 'Hips sagging',
         'hip_pike': 'Hips too high'}
NOT_JUDGED = {'view_not_side': 'Not judged: turn side-on', 'tracking_unreliable': 'Not judged: tracking',
              'not_assessed': 'Not judged: joints hidden'}


def entry_text(entry: dict):
    """(text, colour) for one rep in the panel."""
    if entry['status'] in ('within_correct_range', 'issues_found', 'partly_within_correct_range'):
        if entry['issues']:
            return ', '.join(SHORT.get(i, i) for i in entry['issues']), RED
        return 'Good form', GREEN
    return NOT_JUDGED.get(entry['status'], 'Not judged'), GREY


def draw_panel(frame: np.ndarray, coach, rows: int = 6, top: int = 80) -> None:
    """Per-rep panel (left, under the top bar): totals and the last `rows` reps, newest first."""
    if coach is None or not coach.enabled:
        return
    s = coach.summary()
    h, w = frame.shape[:2]
    width = min(330, w // 2)
    height = 58 + 24 * max(1, min(rows, len(s['reps_detail'])))
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, top), (8 + width, top + height), (15, 15, 15), -1)
    cv2.addWeighted(overlay, .75, frame, .25, 0, frame)
    cv2.putText(frame, 'LIVE REPORT', (18, top + 20), cv2.FONT_HERSHEY_SIMPLEX, .5, WHITE, 1, cv2.LINE_AA)
    totals = f"Reps {s['reps']}   Good {s['within_correct_range']}   Issues {s['with_issues']}"
    cv2.putText(frame, totals, (18, top + 42), cv2.FONT_HERSHEY_SIMPLEX, .45, WHITE, 1, cv2.LINE_AA)
    detail = s['reps_detail'][::-1][:rows]
    if not detail:
        cv2.putText(frame, 'Film side-on: each rep is judged after it ends', (18, top + 66),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, GREY, 1, cv2.LINE_AA)
    for k, e in enumerate(detail):
        text, colour = entry_text(e)
        line = f"#{e['rep']:<3} {text}"
        while cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)[0][0] > width - 20 and len(line) > 8:
            line = line[:-2] + '.'
        cv2.putText(frame, line, (18, top + 66 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, .45, colour, 1, cv2.LINE_AA)


def save_report(coach, started: float, *, root: Path = REPORTS) -> Optional[Path]:
    """Write report.json and report.html for a session with at least one rep; returns the folder."""
    if coach is None or not coach.enabled or not coach.history:
        return None
    s = coach.summary()
    stamp = datetime.fromtimestamp(started).strftime('%Y%m%d_%H%M%S')
    folder = root/f'{stamp}_{coach.exercise}'
    n = 1
    while folder.exists():                       # never overwrite an earlier report
        n += 1
        folder = root/f'{stamp}_{coach.exercise}_{n}'
    folder.mkdir(parents=True)
    report = dict(version='live_session_report_v1', started=datetime.fromtimestamp(started).isoformat(timespec='seconds'),
                  ended=datetime.now().isoformat(timespec='seconds'), duration_sec=round(time.time() - started, 1),
                  stored='verdicts and numbers only; no video, images or keypoints', **s)
    (folder/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    (folder/'report.html').write_text(render_html(report), encoding='utf-8')
    return folder


def render_html(r: dict) -> str:
    esc = html.escape
    rows = []
    for e in r['reps_detail']:
        text, colour = entry_text(e)
        kind = 'ok' if colour == GREEN else 'bad' if colour == RED else 'muted'
        rows.append(f"<tr><td>{e['rep']}</td><td>{e['at_sec']:.1f}</td><td class='{kind}'>{esc(text)}</td>"
                    f"<td>{esc(e['message'])}</td></tr>")
    issues = ''.join(f"<li>{n} &times; {esc(r['issue_labels'].get(k, k))}</li>" for k, n in r['issue_counts'].items())
    not_judged = ''.join(f"<li>{n} &times; {esc(NOT_JUDGED.get(k, k))}</li>" for k, n in r['not_judged'].items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live session report</title>
<style>
:root {{ --bg:#ffffff; --fg:#1d1d1f; --muted:#6e6e73; --line:#e5e5ea; --ok:#1a7f37; --bad:#c62828; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141416; --fg:#f2f2f7; --muted:#a1a1a6; --line:#2c2c2e; --ok:#4cc26a; --bad:#ff6b6b; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:820px; padding:24px 16px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} .muted {{ color:var(--muted); }} .ok {{ color:var(--ok); }} .bad {{ color:var(--bad); }}
.tiles {{ display:flex; gap:12px; flex-wrap:wrap; margin:18px 0; }}
.tile {{ border:1px solid var(--line); border-radius:10px; padding:10px 14px; min-width:110px; }}
.tile b {{ display:block; font-size:24px; }}
table {{ border-collapse:collapse; width:100%; }} td, th {{ border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; }}
</style></head><body>
<h1>Live session: {esc(r['exercise'])}</h1>
<div class="muted">{esc(r['started'])} to {esc(r['ended'])} ({r['duration_sec']:.0f} s)</div>
<div class="tiles">
<div class="tile"><b>{r['reps']}</b>reps counted</div>
<div class="tile"><b class="ok">{r['within_correct_range']}</b>good form</div>
<div class="tile"><b class="bad">{r['with_issues']}</b>with issues</div>
<div class="tile"><b>{r['reps'] - r['judged'] if r['reps'] >= r['judged'] else 0}</b>not judged</div>
</div>
{'<h2>Issues</h2><ul>' + issues + '</ul>' if issues else ''}
{'<h2>Not judged</h2><ul>' + not_judged + '</ul>' if not_judged else ''}
<h2>Every rep</h2>
<table><tr><th>#</th><th>At (s)</th><th>Verdict</th><th>Cue</th></tr>{''.join(rows)}</table>
<p class="muted">{esc(r['note'])} Stored: {esc(r['stored'])}.</p>
</body></html>
"""
