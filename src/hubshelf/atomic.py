"""Write-then-rename helpers: a reader never sees a half-written file, and an interrupt leaves no
``.tmp`` behind.

Each write goes to its own hidden temp file beside the target (created exclusively, so two
processes writing the same target never share one), which is flushed to the disk before the rename
(``F_FULLFSYNC`` on macOS, where a plain ``fsync`` does not reach the platter), and on POSIX the
folder is flushed after it, so a power loss leaves the old file or the new one, never an empty or
truncated one. Standard library only (besides ``hubshelf.interrupt``). The rename is
``Path.replace``: atomic on POSIX; on Windows (untested) it fails while the target is open
elsewhere, see DESIGN.md.
"""

from __future__ import annotations

import os
import secrets
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from hubshelf import interrupt


def _sync_file(path: Path) -> None:
    """Flush ``path``'s content to the disk."""
    with path.open("rb+") as handle:
        if sys.platform == "darwin":
            import fcntl

            try:
                fcntl.fcntl(handle.fileno(), fcntl.F_FULLFSYNC)
                return
            except OSError:
                pass  # not supported by this file system: a plain fsync is the best there is
        os.fsync(handle.fileno())


def _sync_folder(folder: Path) -> None:
    """Flush a folder's entries (the rename) to the disk on POSIX; Windows has no such call."""
    if os.name == "nt":
        return
    try:
        descriptor = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass  # some file systems refuse it for folders; the file itself was synced
    finally:
        os.close(descriptor)


def _new_temp(path: Path) -> Path:
    """Create an empty, unique ``.<name>.<random>.tmp`` beside ``path``, with the mode a plain new
    file gets (``tempfile.mkstemp`` would make it owner-only)."""
    while True:
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
        try:
            os.close(os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
        except FileExistsError:
            continue
        return tmp


@contextmanager
def atomic_path(path: Path) -> Generator[Path]:
    """Yield a unique temp path beside ``path`` (an empty file, ending in ``.tmp``); on a clean
    exit it is synced to the disk and replaces ``path``, otherwise it is removed. The parent folder
    is created."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _new_temp(path)
    with interrupt.cleanup_scope(lambda: tmp.unlink(missing_ok=True)):
        yield tmp
        _sync_file(tmp)
        tmp.replace(path)
    _sync_folder(path.parent)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through ``atomic_path``."""
    with atomic_path(path) as tmp:
        tmp.write_bytes(data)


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` (UTF-8) to ``path`` through ``atomic_path``."""
    with atomic_path(path) as tmp:
        tmp.write_text(text, encoding="utf-8")
