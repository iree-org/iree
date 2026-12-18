#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Extracts a workflow run artifact through a cache on the runner host.

Downloads the artifact zip once per host into a cache directory and extracts
it for each job. Every use checks the cached zip against the SHA-256 digest
that the GitHub API reports for the artifact and downloads it again on a
mismatch. Exits with a non-zero status on any error.

Usage:
  GH_TOKEN=... fetch_cached_artifact.py --run-id=RUN_ID \\
      --name=linux_x86_64_release_packages --output-dir=.packages

The cache directory is `--cache-dir`, else `$IREE_PKGCI_ARTIFACT_CACHE_DIR`,
else `~/.cache/iree-pkgci-artifacts`.
"""

import argparse
import errno
import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

GITHUB_API_URL = "https://api.github.com"
CHUNK_SIZE = 1 << 20
SOCKET_TIMEOUT_SECONDS = 60


class CacheError(RuntimeError):
    pass


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True, help="Workflow run ID")
    parser.add_argument("--name", required=True, help="Artifact name")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Directory to extract into"
    )
    parser.add_argument(
        "--repository",
        default=os.environ.get("GITHUB_REPOSITORY", "iree-org/iree"),
        help="Repository as OWNER/NAME",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "IREE_PKGCI_ARTIFACT_CACHE_DIR",
                Path.home() / ".cache" / "iree-pkgci-artifacts",
            )
        ),
    )
    parser.add_argument("--max-entries", type=int, default=20)
    parser.add_argument("--max-age-hours", type=float, default=24)
    parser.add_argument("--lock-timeout-seconds", type=float, default=900)
    parser.add_argument("--min-free-bytes", type=int, default=5 << 30)
    parser.add_argument(
        "--api-url", default=os.environ.get("GITHUB_API_URL", GITHUB_API_URL)
    )
    return parser.parse_args(argv)


def open_api(args, path: str):
    request = urllib.request.Request(f"{args.api_url}{path}")
    request.add_unredirected_header("Accept", "application/vnd.github+json")
    request.add_unredirected_header("X-GitHub-Api-Version", "2022-11-28")
    token = os.environ.get("GH_TOKEN", "")
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(request, timeout=SOCKET_TIMEOUT_SECONDS)


def find_artifact(args) -> dict:
    query = urllib.parse.urlencode({"name": args.name, "per_page": 100})
    with open_api(
        args, f"/repos/{args.repository}/actions/runs/{args.run_id}/artifacts?{query}"
    ) as response:
        data = json.load(response)
    artifacts = [
        artifact
        for artifact in data["artifacts"]
        if artifact["name"] == args.name and not artifact["expired"]
    ]
    if not artifacts:
        raise CacheError(f"No artifact {args.name} in run {args.run_id}")
    artifact = max(artifacts, key=lambda artifact: artifact["id"])
    algorithm, _, digest = (artifact.get("digest") or "").partition(":")
    if algorithm != "sha256" or len(digest) != 64:
        raise CacheError(f"Artifact {artifact['id']} has no SHA-256 digest")
    artifact["sha256"] = digest.lower()
    return artifact


def copy_with_digest(source, destination) -> str:
    sha256 = hashlib.sha256()
    while chunk := source.read(CHUNK_SIZE):
        sha256.update(chunk)
        destination.write(chunk)
    return sha256.hexdigest()


class FileLock:
    def __init__(self, path: Path):
        self.path = path
        self.file = None

    def try_acquire(self) -> bool:
        file = open(self.path, "a+b")
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            file.close()
            if error.errno in (errno.EAGAIN, errno.EACCES):
                return False
            raise
        try:
            same_file = os.path.samestat(os.fstat(file.fileno()), os.stat(self.path))
        except FileNotFoundError:
            same_file = False
        if not same_file:
            file.close()
            return False
        self.file = file
        return True

    def acquire(self, timeout_seconds: float):
        deadline = time.monotonic() + timeout_seconds
        while not self.try_acquire():
            if time.monotonic() > deadline:
                raise CacheError(f"Timed out waiting for {self.path}")
            time.sleep(1)

    def release(self, remove: bool = False):
        if remove:
            self.path.unlink(missing_ok=True)
        self.file.close()
        self.file = None


def download_entry(args, artifact: dict, entry: Path):
    usage = shutil.disk_usage(args.cache_dir)
    if usage.free < artifact["size_in_bytes"] + args.min_free_bytes:
        raise CacheError(f"Not enough free space in {args.cache_dir}")
    print(f"Downloading artifact {artifact['id']} ({artifact['size_in_bytes']} bytes)")
    start = time.monotonic()
    with tempfile.NamedTemporaryFile(
        dir=args.cache_dir, prefix=f"{entry.name}.", suffix=".partial", delete=False
    ) as partial:
        try:
            with open_api(
                args,
                f"/repos/{args.repository}/actions/artifacts/{artifact['id']}/zip",
            ) as response:
                digest = copy_with_digest(response, partial)
            partial.flush()
            os.fsync(partial.fileno())
            if digest != artifact["sha256"]:
                raise CacheError(f"Downloaded artifact has digest {digest}")
            os.replace(partial.name, entry)
        except BaseException:
            Path(partial.name).unlink(missing_ok=True)
            raise
    seconds = time.monotonic() - start
    print(
        f"Downloaded in {seconds:.1f} s "
        f"({artifact['size_in_bytes'] / max(seconds, 1e-3) / 1e6:.2f} MB/s)"
    )


def copy_verified_entry(artifact: dict, entry: Path, copy: Path) -> bool:
    with open(entry, "rb") as source, open(copy, "wb") as destination:
        digest = copy_with_digest(source, destination)
    if digest == artifact["sha256"]:
        return True
    print(f"Cache entry {entry} has digest {digest}, removing it")
    entry.unlink(missing_ok=True)
    return False


def fetch_to(args, artifact: dict, copy: Path):
    key = f"{artifact['id']}-{artifact['sha256']}"
    entry = args.cache_dir / f"{key}.zip"
    lock = FileLock(args.cache_dir / f"{key}.lock")
    lock.acquire(args.lock_timeout_seconds)
    try:
        if entry.is_file() and copy_verified_entry(artifact, entry, copy):
            print(f"Using cached artifact {entry}")
        else:
            entry.unlink(missing_ok=True)
            download_entry(args, artifact, entry)
            if not copy_verified_entry(artifact, entry, copy):
                raise CacheError(f"Cache entry {entry} changed after download")
        os.utime(entry)
    finally:
        lock.release()


def remove_stale_entries(args, keep: Path):
    now = time.time()
    max_age_seconds = args.max_age_hours * 3600
    entries = []
    orphan_locks = []
    for path in args.cache_dir.iterdir():
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            continue
        if path.suffix == ".partial" and now - mtime > max_age_seconds:
            path.unlink(missing_ok=True)
        elif path.suffix == ".zip" and path != keep:
            entries.append((mtime, path))
        elif path.suffix == ".lock" and now - mtime > max_age_seconds:
            if not path.with_suffix(".zip").exists():
                orphan_locks.append(path)
    entries.sort(reverse=True)
    for index, (mtime, path) in enumerate(entries):
        too_many = index + 1 >= args.max_entries
        too_old = now - mtime > max_age_seconds
        if not (too_many or too_old):
            continue
        lock = FileLock(path.with_suffix(".lock"))
        if not lock.try_acquire():
            continue
        print(f"Removing cache entry {path}")
        path.unlink(missing_ok=True)
        lock.release(remove=True)
    for path in orphan_locks:
        lock = FileLock(path)
        if lock.try_acquire():
            lock.release(remove=True)


def main(args):
    artifact = find_artifact(args)
    args.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp_dir:
        copy = Path(temp_dir) / "artifact.zip"
        fetch_to(args, artifact, copy)
        with zipfile.ZipFile(copy) as archive:
            archive.extractall(args.output_dir)
    print(f"Extracted {args.name} to {args.output_dir}")
    remove_stale_entries(
        args, args.cache_dir / f"{artifact['id']}-{artifact['sha256']}.zip"
    )


if __name__ == "__main__":
    try:
        main(parse_arguments())
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
