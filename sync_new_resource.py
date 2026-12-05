"""Inspect or download alphabet feature files listed in Lab/new_resource/samples.csv.

The default run is read-only. Downloads need an OAuth token with access to the
Drive files; no token is read and no network request is made during inspection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse


LAB_ROOT = Path(__file__).resolve().parent.parent
RESOURCE_ROOT = LAB_ROOT / "new_resource"
DEFAULT_DATASET_ROOT = LAB_ROOT.parent / "VOYA-Collector" / "dataset"
DRIVE_FILE_RE = re.compile(r"^/file/d/([A-Za-z0-9_-]+)(?:/|$)")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def file_id(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme != "https" or parsed.hostname != "drive.google.com":
        raise ValueError(f"Expected a Google Drive file URL: {url}")
    match = DRIVE_FILE_RE.match(parsed.path)
    if not match:
        raise ValueError(f"Cannot extract file ID: {url}")
    return match.group(1)


def local_target(root: Path, key: str) -> Path:
    posix = PurePosixPath(key.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts or len(posix.parts) < 2:
        raise ValueError(f"Unsafe storage key: {key}")
    if posix.parts[0] != "features" or posix.suffix.lower() != ".npz":
        raise ValueError(f"Expected a feature NPZ storage key: {key}")
    target = root.joinpath(*posix.parts).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"Storage key escapes dataset root: {key}")
    return target


def valid_feature(path: Path) -> bool:
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as archive:
            if "sequence" not in archive:
                return False
            sequence = archive["sequence"]
            return sequence.shape == (60, 126) and np.issubdtype(sequence.dtype, np.number) and bool(np.isfinite(sequence).all())
    except (OSError, ValueError, KeyError, ImportError):
        return False


def drive_service(token: Path):
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise RuntimeError("Install google-api-python-client and google-auth-oauthlib to download") from exc
    if not token.is_file():
        raise FileNotFoundError(f"OAuth token not found: {token}")
    credentials = Credentials.from_authorized_user_file(str(token))
    if not credentials.valid:
        if not credentials.refresh_token:
            raise RuntimeError("OAuth token has expired and has no refresh token")
        credentials.refresh(Request())
    return build("drive", "v3", credentials=credentials, cache_discovery=False)


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(service, drive_id: str, target: Path) -> None:
    from googleapiclient.http import MediaIoBaseDownload

    meta = service.files().get(
        fileId=drive_id, fields="id,name,mimeType,size,md5Checksum", supportsAllDrives=True
    ).execute(num_retries=3)
    if meta.get("mimeType") == "application/vnd.google-apps.folder":
        raise ValueError(f"Drive ID is a folder: {drive_id}")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".download-", suffix=".npz", dir=target.parent)
    os.close(descriptor)
    temp_path = Path(temporary)
    try:
        with temp_path.open("wb") as stream:
            request = service.files().get_media(fileId=drive_id, supportsAllDrives=True)
            downloader = MediaIoBaseDownload(stream, request, chunksize=8 * 1024 * 1024)
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=3)
        if meta.get("size") and temp_path.stat().st_size != int(meta["size"]):
            raise ValueError(f"Drive size mismatch for {drive_id}")
        if meta.get("md5Checksum") and md5_file(temp_path) != meta["md5Checksum"].lower():
            raise ValueError(f"Drive MD5 mismatch for {drive_id}")
        if not valid_feature(temp_path):
            raise ValueError(f"Downloaded file is not a valid (60, 126) feature NPZ: {drive_id}")
        os.replace(temp_path, target)
    finally:
        temp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=RESOURCE_ROOT / "labels.csv")
    parser.add_argument("--samples", type=Path, default=RESOURCE_ROOT / "samples.csv")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--review", choices=("approved", "all"), default="approved")
    parser.add_argument("--download", action="store_true", help="Download missing NPZ files")
    parser.add_argument("--token", type=Path, help="Google OAuth token.json with access to the files")
    parser.add_argument("--limit", type=int, default=0, help="Maximum missing files to download; 0 means all")
    args = parser.parse_args(argv)

    labels = {row["class_uid"]: row for row in read_csv(args.labels)}
    rows = read_csv(args.samples)
    root = args.dataset_root.resolve()
    selected = []
    for row in rows:
        label = labels.get(row.get("class_uid", ""))
        if label is None:
            raise ValueError(f"Unknown class_uid for sample {row.get('sample_uid')}")
        if label.get("recognition_profile") != "alphabet" or label.get("is_active") != "1":
            continue
        if args.review == "approved" and row.get("review_status") != "approved":
            continue
        selected.append(row)

    seen_keys: set[str] = set()
    missing: list[tuple[dict[str, str], str, Path]] = []
    counts: Counter[str] = Counter()
    for row in selected:
        key = row["storage_key"]
        if key in seen_keys:
            raise ValueError(f"Duplicate storage key: {key}")
        seen_keys.add(key)
        drive_id = file_id(row["storage_url"])
        target = local_target(root, key)
        if target.is_file():
            counts["local"] += 1
            continue
        missing.append((row, drive_id, target))
        counts["missing"] += 1

    print(f"Dataset root: {root}")
    print(f"Alphabet rows: {len(selected)} (review={args.review})")
    print(f"Local: {counts['local']}; missing: {counts['missing']}")
    print("Missing by label:", dict(Counter(labels[row["class_uid"]]["label_original"] for row, _, _ in missing)))
    if not args.download or not missing:
        return 0
    if args.token is None:
        parser.error("--token is required with --download when files are missing")
    service = drive_service(args.token)
    if args.limit < 0:
        parser.error("--limit must be non-negative")
    jobs = missing[: args.limit or None]
    errors = 0
    for index, (row, drive_id, target) in enumerate(jobs, 1):
        try:
            download_one(service, drive_id, target)
            print(f"[{index}/{len(jobs)}] downloaded {row['storage_key']}")
        except Exception as exc:
            errors += 1
            print(f"[{index}/{len(jobs)}] ERROR {row['storage_key']}: {exc}", file=sys.stderr)
    print(f"Downloaded: {len(jobs) - errors}; errors: {errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
