"""Resumable download and ingestion of DMA daily AIS archives.

For each day in the configured range (or the days given with --dates):

1. Skip the day if the manifest records it as done for the current filter settings and
   its interim parquet exists.
2. Otherwise download the daily zip from the DMA host into raw_dir, resuming a partial
   ``.part`` file with an HTTP Range request and retrying with backoff. The byte size
   must equal the size in the S3 listing.
3. Compute the zip's sha256.
4. Ingest the zip into interim_dir/YYYY-MM-DD.parquet (see aistraj.data.ingest).
5. Record the day in raw_dir/manifest.json and delete the zip if configured.

Re-running is a no-op for finished days. The plain-HTTP endpoints are used because the
HTTPS host is unreachable from the project container (see docs/environment.md).

Usage::

    uv run python scripts/download_ais.py --config configs/download.yaml
    uv run python scripts/download_ais.py --config configs/download.yaml --dates 2024-03-01
    uv run python scripts/download_ais.py --config configs/download.yaml --list-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import resource
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import requests
import yaml
from tqdm import tqdm

from aistraj.data.ingest import filter_fingerprint, ingest_day, is_day_done

REPO_ROOT = Path(__file__).resolve().parents[1]

LIST_URL = "http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com/"
DOWNLOAD_BASE = "http://aisdata.ais.dk/"
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
KEY_DATE_RE = re.compile(r"aisdk-(\d{4}-\d{2}-\d{2})\.zip$")
CHUNK_BYTES = 1 << 20
HASH_BYTES = 16 << 20
MAX_ATTEMPTS = 5
TIMEOUT = (15, 120)

log = logging.getLogger("download_ais")


@dataclass(frozen=True)
class RemoteFile:
    key: str
    size: int
    etag: str
    last_modified: str


class SizeMismatchError(RuntimeError):
    pass


def parse_listing_page(xml_text: str) -> tuple[list[RemoteFile], str | None]:
    """Parse one page of an S3 ListObjectsV2 response.

    Returns the files on the page and the continuation token for the next page, or None
    when the listing is complete.
    """
    root = ElementTree.fromstring(xml_text)
    files = []
    for node in root.findall(f"{S3_NS}Contents"):
        files.append(
            RemoteFile(
                key=node.findtext(f"{S3_NS}Key", default=""),
                size=int(node.findtext(f"{S3_NS}Size", default="0")),
                etag=node.findtext(f"{S3_NS}ETag", default="").strip('"'),
                last_modified=node.findtext(f"{S3_NS}LastModified", default=""),
            )
        )
    truncated = root.findtext(f"{S3_NS}IsTruncated", default="false") == "true"
    token = root.findtext(f"{S3_NS}NextContinuationToken") if truncated else None
    return files, token


def _get_with_retry(session: requests.Session, url: str, **kwargs: Any) -> requests.Response:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = session.get(url, timeout=TIMEOUT, **kwargs)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            if attempt == MAX_ATTEMPTS:
                raise SystemExit(f"DMA host unreachable after {attempt} tries: {exc}") from exc
            wait = min(60, 2**attempt)
            log.warning("request failed (%s); retry %d in %ds", exc, attempt, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def list_prefix(session: requests.Session, prefix: str) -> Iterator[RemoteFile]:
    """Yield every object under ``prefix``, following continuation tokens."""
    token: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        files, token = parse_listing_page(_get_with_retry(session, LIST_URL, params=params).text)
        yield from files
        if not token:
            return


def index_by_day(files: list[RemoteFile]) -> dict[str, RemoteFile]:
    """Map ``YYYY-MM-DD`` to the daily zip for that day."""
    out: dict[str, RemoteFile] = {}
    for f in files:
        match = KEY_DATE_RE.search(f.key)
        if match:
            out[match.group(1)] = f
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(HASH_BYTES):
            digest.update(block)
    return digest.hexdigest()


def _download_once(session: requests.Session, url: str, part: Path, size: int) -> None:
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        part.unlink()
        offset = 0
    if offset == size:
        return
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with session.get(url, headers=headers, stream=True, timeout=TIMEOUT) as resp:
        resp.raise_for_status()
        if offset and resp.status_code != 206:
            log.info("server ignored Range; restarting %s from byte 0", part.name)
            offset = 0
        mode = "ab" if offset else "wb"
        with (
            part.open(mode) as fh,
            tqdm(
                total=size,
                initial=offset,
                unit="B",
                unit_scale=True,
                desc=part.name,
                mininterval=10,
                file=sys.stderr,
            ) as bar,
        ):
            for chunk in resp.iter_content(chunk_size=CHUNK_BYTES):
                fh.write(chunk)
                bar.update(len(chunk))
    got = part.stat().st_size
    if got != size:
        raise SizeMismatchError(f"{part.name}: {got} bytes on disk, listing says {size}")


def download_zip(session: requests.Session, remote: RemoteFile, dest: Path) -> float:
    """Download ``remote`` to ``dest`` with resume and retries. Returns seconds taken."""
    if dest.exists() and dest.stat().st_size == remote.size:
        return 0.0
    if dest.exists():
        log.warning("%s has the wrong size; downloading again", dest.name)
        dest.unlink()
    part = dest.with_name(dest.name + ".part")
    url = DOWNLOAD_BASE + remote.key
    started = time.perf_counter()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            _download_once(session, url, part, remote.size)
            os.replace(part, dest)
            return time.perf_counter() - started
        except (requests.RequestException, SizeMismatchError, OSError) as exc:
            if attempt == MAX_ATTEMPTS:
                raise
            wait = min(60, 2**attempt)
            log.warning(
                "download of %s failed (%s); retry %d in %ds", remote.key, exc, attempt, wait
            )
            time.sleep(wait)
    raise AssertionError("unreachable")


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"days": {}}
    return json.loads(path.read_text())


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _parse_day(value: Any) -> date:
    return date.fromisoformat(str(value))


def day_range(start: date, end: date) -> list[str]:
    days = []
    current = start
    while current <= end:
        days.append(current.isoformat())
        current += timedelta(days=1)
    return days


def process_day(
    day: str,
    remote: RemoteFile,
    cfg: dict[str, Any],
    session: requests.Session,
    manifest: dict[str, Any],
    manifest_path: Path,
) -> None:
    raw_dir = REPO_ROOT / cfg["raw_dir"]
    interim_dir = REPO_ROOT / cfg["interim_dir"]
    zip_path = raw_dir / Path(remote.key).name
    out_parquet = interim_dir / f"{day}.parquet"

    log.info("%s: downloading %s (%.1f MB)", day, remote.key, remote.size / 1e6)
    download_seconds = download_zip(session, remote, zip_path)
    if download_seconds:
        log.info("%s: downloaded in %.1f s", day, download_seconds)
    sha = sha256_file(zip_path)
    log.info("%s: sha256 %s", day, sha)

    log.info("%s: ingesting", day)
    counts = ingest_day(
        zip_path,
        out_parquet,
        cfg["bbox"],
        cfg["keep_mobile_types"],
        chunk_rows=int(cfg["chunk_rows"]),
    )
    parquet_bytes = out_parquet.stat().st_size
    log.info(
        "%s: ingested in %.1f s: rows read %d, kept %d, parquet %.1f MB",
        day,
        counts.seconds,
        counts.rows_read,
        counts.rows_kept,
        parquet_bytes / 1e6,
    )

    manifest["days"][day] = {
        "key": remote.key,
        "size": remote.size,
        "etag": remote.etag,
        "last_modified": remote.last_modified,
        "sha256": sha,
        "download_seconds": round(download_seconds, 2),
        "rows_read": counts.rows_read,
        "rows_kept": counts.rows_kept,
        "ingest_seconds": round(counts.seconds, 2),
        "parquet_bytes": parquet_bytes,
        "filter_hash": filter_fingerprint(cfg["bbox"], cfg["keep_mobile_types"]),
        "done": True,
    }
    save_manifest(manifest_path, manifest)
    if cfg["delete_zip_after_ingest"]:
        zip_path.unlink()
        log.info("%s: deleted %s", day, zip_path.name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dates", nargs="+", metavar="YYYY-MM-DD", help="override the date range")
    parser.add_argument("--list-only", action="store_true", help="print remote keys and exit")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    cfg = yaml.safe_load(args.config.read_text())
    started = time.perf_counter()

    if args.dates:
        days = sorted({date.fromisoformat(d).isoformat() for d in args.dates})
    else:
        days = day_range(_parse_day(cfg["start_date"]), _parse_day(cfg["end_date"]))

    raw_dir = REPO_ROOT / cfg["raw_dir"]
    interim_dir = REPO_ROOT / cfg["interim_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)
    # Append every log line to raw_dir/download.log, so the log sits at a fixed path.
    file_log = logging.FileHandler(raw_dir / "download.log", mode="a")
    file_log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(file_log)
    manifest_path = raw_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    fingerprint = filter_fingerprint(cfg["bbox"], cfg["keep_mobile_types"])

    todo = []
    for day in days:
        parquet_exists = (interim_dir / f"{day}.parquet").exists()
        if not args.list_only and is_day_done(
            manifest["days"].get(day), parquet_exists=parquet_exists, filter_hash=fingerprint
        ):
            log.info("%s: already done, skipping", day)
            continue
        todo.append(day)

    failures: list[str] = []
    if todo:
        session = requests.Session()
        months = sorted({d[:7] for d in todo})
        remote_files: list[RemoteFile] = []
        for month in months:
            prefix = f"{month[:4]}/aisdk-{month}"
            remote_files.extend(list_prefix(session, prefix))
        remote_by_day = index_by_day(remote_files)

        for day in todo:
            remote = remote_by_day.get(day)
            if remote is None:
                log.error("%s: no archive found in the DMA listing", day)
                failures.append(day)
                continue
            if args.list_only:
                log.info("%s: %s %d bytes etag=%s", day, remote.key, remote.size, remote.etag)
                continue
            day_started = time.perf_counter()
            try:
                process_day(day, remote, cfg, session, manifest, manifest_path)
            except (OSError, RuntimeError, ValueError, requests.RequestException) as exc:
                log.error(
                    "%s: failed after %.1f s: %s", day, time.perf_counter() - day_started, exc
                )
                failures.append(day)
                continue
            log.info("%s: day finished in %.1f s", day, time.perf_counter() - day_started)
    else:
        log.info("nothing to do: all %d requested day(s) are done", len(days))

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log.info(
        "finished in %.1f s; days requested %d, failed %d; peak RSS %.0f MB",
        time.perf_counter() - started,
        len(days),
        len(failures),
        peak_mb,
    )
    if failures:
        log.error("failed days: %s", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
