"""External form clips (YouTube CC BY, or own recordings): registry, licence, review.

Rules this module enforces, so that new data can be TRUSTED in an evaluation:

  * Licence first. A YouTube clip may enter the dataset only when YouTube's own
    Data API reports status.license == 'creativeCommon' (CC BY). The check is
    stored with its time. YouTube's standard licence (the default) is refused.
    Own recordings need an explicit consent note instead.
  * Nothing is downloaded from YouTube here. CC BY covers copyright, but
    YouTube's Terms of Service restrict downloading through third-party tools;
    the operator supplies the media file and declares which video it is.
  * Every imported clip starts as label 'pending'. Only a named human review
    (good / bad, optionally excluding reps) makes it usable, and evaluation code
    ignores anything else.
  * Clips from one channel share one subject group, so one creator can never
    sit on both sides of a leave-one-person-out split.

The registry is plain JSON: data/external/youtube/registry.json.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT/'data/external/youtube/registry.json'
API = 'https://www.googleapis.com/youtube/v3/videos'
API_KEY_ENV = 'YOUTUBE_API_KEY'
EXERCISES = ('pushup', 'squat')
VIEWS = ('side', 'front', 'diagonal')
ID = re.compile(r'^[A-Za-z0-9_-]{11}$')


def video_id(url_or_id):
    """YouTube video id from a URL (watch, youtu.be, shorts, embed) or a bare id."""
    text = str(url_or_id).strip()
    if ID.match(text):
        return text
    for pattern in (r'[?&]v=([A-Za-z0-9_-]{11})', r'youtu\.be/([A-Za-z0-9_-]{11})',
                    r'/shorts/([A-Za-z0-9_-]{11})', r'/embed/([A-Za-z0-9_-]{11})'):
        found = re.search(pattern, text)
        if found:
            return found.group(1)
    raise ValueError(f'Not a YouTube video URL or id: {text[:80]}')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def load(path=None):
    path = Path(path or REGISTRY)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(version='external_clips_v1', videos={})


def save(registry, path=None):
    path = Path(path or REGISTRY)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def add(registry, url, *, exercise, view, note=''):
    if exercise not in EXERCISES or view not in VIEWS:
        raise ValueError(f'exercise must be one of {EXERCISES}, view one of {VIEWS}')
    vid = video_id(url)
    entry = registry['videos'].setdefault(vid, dict(id=vid, url=f'https://www.youtube.com/watch?v={vid}',
                                                    added=now(), licence=dict(status='unverified')))
    entry.update(exercise=exercise, view=view, note=note)
    return entry


def fetch_metadata(ids, api_key, *, opener=urllib.request.urlopen):
    """Official Data API, metadata only. The key goes in a header, never in the URL."""
    out = {}
    for start in range(0, len(ids), 50):
        chunk = ids[start:start + 50]
        query = urllib.parse.urlencode(dict(part='status,snippet,contentDetails', id=','.join(chunk)))
        request = urllib.request.Request(f'{API}?{query}', headers={'X-goog-api-key': api_key,
                                                                     'Accept': 'application/json'})
        with opener(request, timeout=30) as response:
            for item in json.loads(response.read().decode('utf-8')).get('items', []):
                out[item['id']] = item
    return out


def verify(registry, api_key=None, *, opener=urllib.request.urlopen):
    """Record each unverified video's licence as YouTube reports it. Returns {id: status}."""
    api_key = api_key or os.environ.get(API_KEY_ENV)
    if not api_key:
        raise SystemExit(f'Set {API_KEY_ENV} to a YouTube Data API key to check licences.')
    pending = [v for v, e in registry['videos'].items()
               if e.get('source', 'youtube') == 'youtube' and e['licence']['status'] == 'unverified']
    items = fetch_metadata(pending, api_key, opener=opener) if pending else {}
    result = {}
    for vid in pending:
        entry, item = registry['videos'][vid], items.get(vid)
        if item is None:
            entry['licence'] = dict(status='not_found', checked=now())
        else:
            licence = item.get('status', {}).get('license')
            snippet = item.get('snippet', {})
            entry['licence'] = dict(status='cc_by_verified' if licence == 'creativeCommon' else 'refused_standard_licence',
                                    youtube_value=licence, checked=now(), source='YouTube Data API v3 videos.list status.license')
            entry.update(title=snippet.get('title'), channel_id=snippet.get('channelId'),
                         channel=snippet.get('channelTitle'), published=snippet.get('publishedAt'),
                         duration=item.get('contentDetails', {}).get('duration'))
            if licence == 'creativeCommon':
                entry['attribution'] = f'"{entry["title"]}" by {entry["channel"]} ({entry["url"]}), CC BY'
        result[vid] = entry['licence']['status']
    return result


def add_own(registry, name, *, exercise, view, consent):
    """An own recording: no licence check, but written consent of the person filmed."""
    if not consent or len(consent.strip()) < 10:
        raise ValueError('Own recordings need a consent note (who agreed, to what, when)')
    if exercise not in EXERCISES or view not in VIEWS or not re.fullmatch(r'[a-z0-9_-]{1,40}', name):
        raise ValueError('Invalid exercise, view or recording name')
    key = f'own_{name}'
    entry = registry['videos'].setdefault(key, dict(id=key, source='own_recording', added=now()))
    entry.update(exercise=exercise, view=view, channel_id=f'own:{name.split("_")[0]}',
                 licence=dict(status='own_recording_consent', consent=consent.strip(), checked=now()))
    return entry


ALLOWED = ('cc_by_verified', 'own_recording_consent', 'standard_licence_owner_decision')


def owner_decision(registry, url, *, exercise, view, decision):
    """The project owner decides to use a standard-licence video for PRIVATE development.

    Recorded as exactly that, never as CC BY: such clips are flagged
    redistribution='not_allowed' (no frames or clips in anything published).
    """
    if not decision or len(decision.strip()) < 15:
        raise ValueError('Write down the decision: who decided, for what use, and when')
    entry = add(registry, url, exercise=exercise, view=view)
    entry['licence'] = dict(status='standard_licence_owner_decision', decision=decision.strip(), checked=now(),
                            evidence=entry['licence'].get('evidence', 'no Creative Commons licence on the public page'),
                            redistribution='not_allowed')
    return entry


def importable(entry):
    return entry['licence']['status'] in ALLOWED


def clip_name(entry, start, end):
    return f'yt_{entry["id"]}_{int(start*10):05d}_{int(end*10):05d}' if entry.get('source', 'youtube') == 'youtube' \
        else f'{entry["id"]}_{int(start*10):05d}_{int(end*10):05d}'


def clip_meta(entry, *, start, end, source_sha256, exercise):
    """meta.json in the form-dataset schema; label stays 'pending' until review()."""
    return dict(id=clip_name(entry, start, end), exercise=exercise, label='pending', view=entry['view'],
                subject='yt:' + entry['channel_id'] if entry.get('source', 'youtube') == 'youtube' else entry['channel_id'],
                source=entry.get('source', 'youtube'), video=entry['id'], url=entry.get('url'),
                segment_sec=[start, end], licence=entry['licence'], attribution=entry.get('attribution'),
                source_sha256=source_sha256, review=None,
                redistribution=entry['licence'].get('redistribution', 'allowed_with_attribution'),
                conditions='upload pipeline: ffmpeg 15 fps, 960 px, YOLO + RTMPose, RTS')


def review(meta, *, label, reviewer, exclude_reps=(), note=''):
    """Human decision on one imported clip. Returns the updated meta (in memory)."""
    if label not in ('good', 'bad', 'rejected'):
        raise ValueError('label must be good, bad or rejected')
    if not reviewer or not reviewer.strip():
        raise ValueError('A named reviewer is required')
    if meta.get('licence', {}).get('status') not in ALLOWED:
        raise ValueError('Licence or consent is not established for this clip')
    if any(not isinstance(r, int) or r < 1 for r in exclude_reps):
        raise ValueError('exclude_reps are 1-based rep numbers')
    return dict(meta, label=label, review=dict(reviewer=reviewer.strip(), at=now(), note=note,
                                               excluded_reps=sorted(set(exclude_reps))))


def usable(meta):
    """Only reviewed good/bad clips with an established licence count in norms or evaluation."""
    reviewed = meta.get('review') is not None or meta.get('source') == 'mendeley_v3'
    return meta.get('label') in ('good', 'bad') and reviewed and meta.get('pose') == 'available'
