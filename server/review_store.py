"""Small persistent, local-only review job store. No model imports."""
import json
from pathlib import Path
import re
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
REVIEWS = ROOT / 'results' / 'uploaded_reviews'
MAX_BYTES = 128 * 1024 * 1024
MAX_SECONDS = 120
MAX_STORAGE = 2 * 1024**3
TERMINAL = {'completed', 'failed', 'cancelled'}


def job_path(root, identifier):
    root = Path(root).resolve()
    if not re.fullmatch(r'[a-f0-9]{32}', identifier):
        raise ValueError('Invalid review identifier')
    path = (root / identifier).resolve()
    if path.parent != root:
        raise ValueError('Review path escaped storage')
    return path


def read_status(folder):
    return json.loads((Path(folder)/'status.json').read_text(encoding='utf-8'))


def write_status(folder, **values):
    folder = Path(folder)
    path = folder/'status.json'
    data = read_status(folder) if path.exists() else {}
    data.update(values, updated_at=datetime.now(timezone.utc).isoformat())
    temp = folder/'status.tmp'
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)
    return data
