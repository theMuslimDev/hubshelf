"""Completion markers: ``<file>.done`` beside an artifact's main file.

A step writes the marker once, after its final write, so an artifact without a marker means a step
that did not finish. The marker is JSON:
``name`` (the label you pass or the file name), ``finished_utc`` (ISO 8601, UTC), ``size`` and
``sha256`` of the file, ``git_commit`` (only when you pass ``git_dir``; ``null`` when git is not
available) and any extra fields passed to ``mark_complete``. A step that fetched its input from the
Hub can record ``inputs=fetch_result.input_record()`` (sha256 and revision per file).

The size and sha256 tie the marker to the file it was written for. ``is_complete`` is false once the
file has been rewritten (a rerun that crashed or wrote different output), and true after
``HubStore.cleanup`` removed a verified file when the ``.hfref`` pointer left behind has the same
sha256. A marker written before these fields existed counts by existence alone. ``HubStore.fetch``
leaves out a marker on the Hub whose sha256 is not the fetched file's, so a rerun's output pushed
without a new marker never arrives complete on another machine.

Functions here take a path; ``Registry`` has key-based versions. Standard library only.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hubshelf.atomic import write_text_atomic
from hubshelf.hashing import sha256
from hubshelf.pointers import read_pointer

logger = logging.getLogger(__name__)

MARKER_SUFFIX = ".done"


def marker_path(path: Path) -> Path:
    """``<file>.done`` beside ``path``."""
    return path.with_name(path.name + MARKER_SUFFIX)


def _git_commit(directory: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git is found on PATH, as in a shell
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def mark_complete(
    path: Path,
    *,
    name: str | None = None,
    git_dir: Path | None = None,
    extra: Mapping[str, Any] | None = None,
    **info: Any,
) -> Path:
    """Write the marker of ``path`` atomically, with ``extra`` and then ``info`` merged over the
    default fields; returns its path. ``extra`` takes any field name, ``name``, ``path`` and
    ``git_dir`` included. ``size`` and ``sha256`` of the file are always recorded, so the file must
    exist (``FileNotFoundError`` otherwise).

    ``git_dir`` is opt-in: with a folder inside a git checkout, the current HEAD is recorded as
    ``git_commit``.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no such file, so it cannot be marked complete")
    record: dict[str, Any] = {
        "name": name or path.name,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if git_dir is not None:
        record["git_commit"] = _git_commit(git_dir)
    record.update(extra or {})
    record.update(info)
    record["size"] = path.stat().st_size
    record["sha256"] = sha256(path)
    target = marker_path(path)
    write_text_atomic(target, json.dumps(record, indent=2, default=str) + "\n")
    logger.info(f"completion marker written: {target}")
    return target


def is_complete(path: Path, *, check_hash: bool = False) -> bool:
    """True when the marker of ``path`` still describes the file.

    With the file present its size must match the marker (and its sha256 too with ``check_hash``,
    which reads the whole file). With the file gone, a ``.hfref`` pointer with the marker's sha256
    must be there. False without a readable marker; a marker without ``size`` and ``sha256``
    (written by an older version) counts by existence.
    """
    record = read_marker(path)
    if record is None:
        return False
    size, digest = record.get("size"), record.get("sha256")
    if size is None and digest is None:
        return True
    if path.is_file():
        if path.stat().st_size != size:
            return False
        return not check_hash or sha256(path) == digest
    pointer = read_pointer(path)
    return pointer is not None and pointer.sha256 == digest


def read_marker(path: Path) -> dict[str, Any] | None:
    """The marker content, or ``None`` when absent or unreadable."""
    target = marker_path(path)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]


def clear_marker(path: Path) -> bool:
    """Remove the marker of ``path`` (a rerun is starting); returns whether one existed."""
    target = marker_path(path)
    try:
        target.unlink()
    except FileNotFoundError:
        return False
    logger.info(f"completion marker removed: {target}")
    return True
