"""Hashing, comparison and commit-batching helpers for the Hub backend.

A file on the Hub equals a local file when the sizes match and the content hash matches: the sha256
stored by LFS for large files, the git blob id for small files that are not stored in LFS. Uploads
go in commits of at most ``BATCH_BYTES`` bytes and ``BATCH_FILES`` files, so an interrupted push is
finished by running it again. Standard library only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

BATCH_BYTES = 1_500_000_000
BATCH_FILES = 400


def sha256(path: Path) -> str:
    """Hex sha256 of a file, read in chunks."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Sha256Cache:
    """sha256 per file for the length of one operation, keyed by path, size and modification time,
    so a file that status, push and verify all look at in one call is read once."""

    def __init__(self) -> None:
        self._known: dict[tuple[Path, int, int], str] = {}

    def __call__(self, path: Path) -> str:
        info = path.stat()
        key = (path, info.st_size, info.st_mtime_ns)
        if key not in self._known:
            self._known[key] = sha256(path)
        return self._known[key]


def git_blob_sha1(data: bytes) -> str:
    """Git blob id of ``data`` (what the Hub reports for files that are not stored in LFS)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def same_content(
    remote_size: int | None,
    remote_sha256: str | None,
    remote_blob: str | None,
    size: int,
    digest: Callable[[], str],
    blob: Callable[[], str],
) -> bool:
    """True when the remote values equal the local ones (sha256 for LFS files, blob id otherwise).

    ``digest`` and ``blob`` are only called when needed, so a size mismatch costs no hashing.
    """
    if remote_size != size:
        return False
    if remote_sha256 is not None:
        return remote_sha256 == digest()
    return remote_blob == blob()


def split_batches(sizes: Sequence[tuple[str, int]]) -> list[list[str]]:
    """Split (name, size) pairs into commits of at most ``BATCH_BYTES`` bytes and ``BATCH_FILES``
    files."""
    out: list[list[str]] = [[]]
    total = 0
    for name, n in sizes:
        if out[-1] and (total + n > BATCH_BYTES or len(out[-1]) >= BATCH_FILES):
            out.append([])
            total = 0
        out[-1].append(name)
        total += n
    return [b for b in out if b]
