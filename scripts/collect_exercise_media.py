"""Collect a reproducible, review-only batch. No files enter the training tree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from urllib.parse import urlencode, urlsplit
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data/external/fitness_batch"
DOI = "https://doi.org/10.17632/kgbb3yn47p.3"
ZIP_ID = "a31fa913-6f29-4c31-b1a6-414a718eebf4"
ZIP_URL = f"https://data.mendeley.com/public-files/datasets/kgbb3yn47p/files/{ZIP_ID}/file_downloaded"
ZIP_SIZE = 3113452092
MENDELEY = {"squat": "squat", "shoulder": "shoulder_press", "push_up": "pushup", "bicep_curl": "bicep_curl"}
AUTHORS = "Duddela Sai Prashanth, Priya Kamath, Rakshith Bhandary, S Ashlesh Pai, Pratham PN, Advith P, Abhishek Mashetty"
DVIDS = {
    "high_knees": ["558574/high-knees"],
    "burpee": ["753244/burpee", "757663/one-minute-burpee-challenge"],
    "mountain_climber": ["558587/mountain-climbers", "757659/one-minute-mountain-climber-challenge"],
    "wall_sit": ["757666/one-minute-wall-sit-challenge"],
    "plank": ["640237/plank", "753559/7-foundational-movements-plank", "745041/pft-planks"],
    "pullup": ["465137/do-pull-up", "877400/pft-prep-perfect-pull-ups"],
    "lunge": ["551832/stationary-forward-lunge"],
    "situp": ["1016256/culture-fitness-sit-ups"],
    "lateral_raise": ["636831/band-side-lateral-raise"],
}
WGER = {194: "tricep_dip", 348: "lateral_raise", 475: "pullup", 205: "lunge", 92: "bicep_curl", 567: "shoulder_press"}


def fetch(url, limit, byte_range=None):
    if urlsplit(url).scheme != "https":
        raise ValueError("HTTPS required")
    cmd = ["curl", "--proto", "=https", "--proto-redir", "=https", "-fsSL",
           "--connect-timeout", "12", "--max-time", "240", "--max-filesize", str(limit)]
    if byte_range:
        cmd.extend(["--range", byte_range])
    # A retry must have a fresh stdout buffer (never append a partial video).
    for attempt in range(2):
        result = subprocess.run(cmd + [url], stdout=subprocess.PIPE)
        if result.returncode == 0:
            return result.stdout
        if result.returncode not in (18, 28, 56) or attempt:
            result.check_returncode()


def catalogue_mendeley(count, tail=None):
    tail_bytes = 524288
    if tail is None:
        tail = fetch(ZIP_URL, tail_bytes, f"-{tail_bytes}")
    if len(tail) != tail_bytes:
        raise ValueError("Truncated central directory")
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        entries = z.infolist()
    by_ex = {ex: {} for ex in MENDELEY.values()}
    for i in entries:
        parts = i.filename.split("/")
        if len(parts) != 5 or parts[1] not in MENDELEY or not parts[-1].endswith(".mp4"):
            continue
        _, source_ex, quality, view, name = parts
        filename_ex = "bicep" if (source_ex == "bicep_curl" and name == "subject_003_bicep_good_side.mp4") else source_ex
        match = re.fullmatch(r"subject_(\d+)_" + re.escape(f"{filename_ex}_{quality}_{view}.mp4"), name)
        if not match or quality not in {"bad", "good"} or view not in {"front", "side", "diagonal"}:
            continue
        ex = MENDELEY[source_ex]
        subject = match[1]
        row = dict(id=f"mv_{Path(name).stem}", exercise=ex, source="mendeley_v3",
                   landing=DOI, media_url=ZIP_URL, archive_member=i.filename,
                   author=AUTHORS, license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
                   subject_group=f"mv:{subject}", view=view, clip_form=quality,
                   extension=".mp4", byte_offset=i.header_offset + ZIP_SIZE - tail_bytes,
                   packed=i.compress_size, size=i.file_size, crc=i.CRC, method=i.compress_type)
        by_ex[ex].setdefault(subject, []).append(row)
    for ex, groups in by_ex.items():
        if not groups:
            raise ValueError(f"No matching source filenames for {ex}")
        # Each subject contributes once before anyone contributes twice. Rotate
        # the first condition so the first batch includes every view and rating.
        ordered = []
        for n, key in enumerate(sorted(groups)):
            rows = sorted(groups[key], key=lambda r: (r["clip_form"], r["view"]))
            j = n % len(rows)
            ordered.append(rows[j:] + rows[:j])
        selected = [g[k] for k in range(max(map(len, ordered))) for g in ordered if k < len(g)]
        yield from selected[:count]


def plain(value):
    return " ".join(html.unescape(re.sub("<[^>]+>", " ", value)).split())


def catalogue_dvids(exercises=None):
    for ex, slugs in DVIDS.items():
        if exercises and ex not in exercises:
            continue
        for slug in slugs:
            page = "https://www.dvidshub.net/video/" + slug
            markup = fetch(page, 3_000_000).decode()
            pd = re.search(r'<h4[^>]*class="public-domain"[^>]*>\s*PUBLIC DOMAIN.*?</h4>(.*?)</div>', markup, re.I | re.S)
            media = re.search(r'<source\s+src="(https://[^"]+\.mp4)"', markup, re.I)
            if not pd or not media:
                print(f"Skip {page}: missing public-domain notice or public player source", file=sys.stderr)
                continue
            yield dict(id="dvids_" + slug.split("/")[0], exercise=ex, source="dvids", landing=page,
                       media_url=html.unescape(media[1]), extension=".mp4", author=plain(pd[1]),
                       license="Public domain (source notice)", license_url=page, variant=slug.split("/")[1])


def catalogue_wger():
    licenses = {r["id"]: r for r in json.loads(fetch("https://wger.de/api/v2/license/", 2_000_000))["results"]}
    for r in json.loads(fetch("https://wger.de/api/v2/video/?limit=100", 3_000_000))["results"]:
        if r["exercise"] not in WGER or r["size"] > 90_000_000:
            continue
        lic = licenses[r["license"]]
        if lic["short_name"] not in {"CC-BY-SA 3", "CC-BY-SA 4", "CC-BY 4", "CC0"} or not r["license_author"]:
            continue
        yield dict(id=f"wger_{r['id']}", exercise=WGER[r["exercise"]], source="wger",
                   landing=f"https://wger.de/api/v2/video/{r['id']}/", media_url=r["video"],
                   extension=Path(urlsplit(r["video"]).path).suffix.lower(), size=r["size"],
                   license=lic["short_name"], license_url=lic["url"], author=r["license_author"],
                   variant=f"wger exercise {r['exercise']}")


def catalogue_commons():
    args = dict(action="query", format="json", prop="imageinfo", iiprop="url|extmetadata|size|sha1",
                titles="File:Jumping jacks and burpees.webm")
    page = next(iter(json.loads(fetch("https://commons.wikimedia.org/w/api.php?" + urlencode(args),
                                     2_000_000))["query"]["pages"].values()))
    info = page["imageinfo"][0]
    meta = info["extmetadata"]
    if meta["LicenseShortName"]["value"] != "CC BY-SA 4.0":
        raise ValueError("Commons license changed")
    yield dict(id="commons_" + str(page["pageid"]), exercise="jumping_jack", source="commons",
               landing=info["descriptionurl"], media_url=info["url"], extension=".webm", size=info["size"],
               author=plain(meta["Artist"]["value"]), license="CC BY-SA 4.0", license_url="https://creativecommons.org/licenses/by-sa/4.0/",
               variant="mixed jumping jacks and burpees; segment exercise intervals before use")


def download(row):
    # The filename is our ID, never a path from an archive or media page.
    if not re.fullmatch("[a-zA-Z0-9_]+", row["id"]) or row["extension"] not in {".mp4", ".mov", ".webm"}:
        raise ValueError(f"Unsupported asset {row['id']}")
    dest = STAGE / "raw" / row["exercise"] / (row["id"] + row["extension"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    sidecar = STAGE / "metadata" / (row["id"] + ".json")
    if dest.exists() and sidecar.exists():
        old = json.loads(sidecar.read_text(encoding="utf-8"))
        if hashlib.sha256(dest.read_bytes()).hexdigest() == old["sha256"]:
            return
        raise ValueError(f"Local file modified: {dest}")
    if "byte_offset" in row:
        start = row["byte_offset"]
        length = row["packed"] + 2048
        blob = fetch(row["media_url"], length, f"{start}-{start+length-1}")
        if blob[:4] != b"PK\x03\x04":
            raise ValueError("Range response does not contain expected ZIP header")
        n, e = struct.unpack_from("<HH", blob, 26)
        if blob[30:30+n].decode() != row["archive_member"] or row["method"] not in (0, 8):
            raise ValueError("Unexpected archive member")
        data = blob[30+n+e:30+n+e+row["packed"]]
        if row["method"] == 8:
            data = zlib.decompress(data, -15)
        if zlib.crc32(data) != row["crc"]:
            raise ValueError("Archive member CRC mismatch")
    elif row["source"] == "wger" and row["size"] > 40_000_000:
        # Keep completed byte ranges when a large MOV times out on this host.
        cache = STAGE / "partial" / row["id"]
        cache.mkdir(parents=True, exist_ok=True)
        chunks = []
        for start in range(0, row["size"], 4 * 1024**2):
            size = min(4 * 1024**2, row["size"] - start)
            part = cache / str(start)
            if not part.is_file() or part.stat().st_size != size:
                piece = fetch(row["media_url"], size, f"{start}-{start + size - 1}")
                if len(piece) != size:
                    raise ValueError("Incomplete media range")
                part.write_bytes(piece)
            chunks.append(part)
        data = b"".join(part.read_bytes() for part in chunks)
    else:
        data = fetch(row["media_url"], 100_000_000)
    if len(data) != row.get("size", len(data)) or len(data) < 1024:
        raise ValueError("Incomplete media file")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    sidecar.parent.mkdir(exist_ok=True)
    sidecar.write_text(json.dumps(dict(row, sha256=hashlib.sha256(data).hexdigest(),
        local_path=dest.relative_to(ROOT).as_posix(), review="pending", modifications="original media"),
        ensure_ascii=False, indent=2), encoding="utf-8")
    if row["source"] == "wger" and row["size"] > 40_000_000:
        for part in chunks:
            part.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", choices=["mendeley", "dvids", "commons", "wger"],
                   default=["mendeley", "dvids", "commons", "wger"])
    p.add_argument("--per-exercise", type=int, default=30, help="Maximum Mendeley clips per exercise")
    p.add_argument("--exercise", action="append", choices=sorted(set(MENDELEY.values()) | set(DVIDS) |
                   set(WGER.values()) | {"jumping_jack"}), help="Only collect selected exercises (repeatable)")
    p.add_argument("--catalog-from-tail", type=Path, help="Export all matching Mendeley members from the local 512 KiB ZIP tail, without downloading videos")
    args = p.parse_args()
    if not 1 <= args.per_exercise <= 156:
        p.error("--per-exercise must be in [1, 156]")
    if args.catalog_from_tail:
        rows = list(catalogue_mendeley(156, args.catalog_from_tail.read_bytes()))
        catalog = ROOT / "results/data_collection/mendeley_candidates.csv"
        catalog.parent.mkdir(parents=True, exist_ok=True)
        with catalog.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} catalogue entries (not a download count)")
        return 0
    collectors = dict(mendeley=lambda: catalogue_mendeley(args.per_exercise), dvids=lambda: catalogue_dvids(args.exercise),
                      commons=catalogue_commons, wger=catalogue_wger)
    failed = 0
    with ThreadPoolExecutor(max_workers=5) as pool:
        for source in args.sources:
            try:
                batch = [r for r in collectors[source]() if not args.exercise or r["exercise"] in args.exercise]
            except Exception as exc:
                print(f"{source}: {exc}", flush=True)
                failed += 1
                continue
            print(f"{source}: {len(batch)} candidates", flush=True)
            jobs = [(r, pool.submit(download, r)) for r in batch]
            for row, future in jobs:
                try:
                    future.result()
                except Exception as exc:
                    print(f"{row['id']}: {exc}", flush=True)
                    failed += 1
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
