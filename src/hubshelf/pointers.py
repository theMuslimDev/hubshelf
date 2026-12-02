"""Pointer files: ``<file>.hfref`` marks a file that left this disk because the Hub holds a verified
copy.

The pointer is JSON: ``path`` (relative to the registry root, posix style), ``sha256``, ``size`` and
``revision`` (the Hub commit the copy was verified at). It is small enough to keep in git, which
makes it a record of exactly which version you used. ``HubStore.fetch`` brings the file back and
deletes the pointer. Standard library only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from hubshelf.atomic import write_text_atomic

POINTER_SUFFIX = ".hfref"


@dataclass(frozen=True)
class Pointer:
    """Content of a pointer file."""

    path: str
    sha256: str
    size: int
    revision: str | None = None


def pointer_path(path: Path) -> Path:
    """``<file>.hfref`` beside ``path``."""
    return path.with_name(path.name + POINTER_SUFFIX)


def write_pointer(path: Path, pointer: Pointer) -> Path:
    """Write the pointer of ``path`` atomically; returns the pointer file."""
    target = pointer_path(path)
    record = {
        "path": pointer.path,
        "sha256": pointer.sha256,
        "size": pointer.size,
        "revision": pointer.revision,
    }
    write_text_atomic(target, json.dumps(record, indent=2) + "\n")
    return target


def read_pointer(path: Path) -> Pointer | None:
    """The pointer of ``path``, or ``None`` when there is none or it is unreadable."""
    try:
        data = json.loads(pointer_path(path).read_text(encoding="utf-8"))
        revision = data.get("revision")
        return Pointer(
            path=str(data["path"]),
            sha256=str(data["sha256"]),
            size=int(data["size"]),
            revision=str(revision) if revision else None,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
