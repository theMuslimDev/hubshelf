"""Per-machine sync state: the base version of each file, kept in ``<root>/.hubshelf/state.json``.

The base of a file is the Hub version this machine last fetched, pushed or found equal on the Hub.
With it ``status`` can tell "I changed it" (the local file differs from the base) from "they changed
it" (the Hub copy differs from the base), so one machine never silently overwrites another's newer
push. The folder holds its own ``.gitignore``: it is local state, like ``.git``, and never belongs
in a repository. A missing or unreadable state file means no bases, which is the cautious answer.
Standard library only.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from hubshelf.atomic import write_text_atomic
from hubshelf.hashing import same_content
from hubshelf.results import RemoteFile

logger = logging.getLogger(__name__)

STATE_DIR = ".hubshelf"
STATE_FILE = "state.json"


@dataclass(frozen=True)
class Base:
    """The version of a file both this machine and the Hub had: its sha256 and size, the git blob
    id the Hub reported (for files outside LFS) and the commit it was seen at."""

    sha256: str
    size: int
    blob_id: str | None = None
    revision: str | None = None

    def matches(self, remote: RemoteFile) -> bool:
        """True when the Hub copy is still this version (by LFS sha256, else by git blob id). Too
        little information to tell counts as changed."""
        return same_content(
            remote.size,
            remote.sha256,
            remote.blob_id,
            self.size,
            lambda: self.sha256,
            lambda: self.blob_id or "",
        )


def state_path(root: Path) -> Path:
    """``<root>/.hubshelf/state.json``."""
    return root / STATE_DIR / STATE_FILE


def _base_from(value: Any) -> Base | None:
    if not isinstance(value, dict):
        return None
    record = cast(dict[str, Any], value)
    try:
        return Base(
            sha256=str(record["sha256"]),
            size=int(record["size"]),
            blob_id=str(record["blob_id"]) if record.get("blob_id") else None,
            revision=str(record["revision"]) if record.get("revision") else None,
        )
    except (KeyError, TypeError, ValueError):
        return None


def load_bases(root: Path) -> dict[str, Base]:
    """Root-relative path -> base; empty when there is no state file or it cannot be read."""
    path = state_path(root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning(
            f"{path} cannot be read ({type(exc).__name__}); treating every file as unseen"
        )
        return {}
    files = cast(dict[str, Any], data).get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict):
        return {}
    bases: dict[str, Base] = {}
    for relative_path, value in cast(dict[str, Any], files).items():
        base = _base_from(value)
        if base is not None:
            bases[relative_path] = base
    return bases


def record_bases(root: Path, updates: Mapping[str, Base]) -> None:
    """Merge ``updates`` (root-relative path -> base) into the state file, written atomically. The
    first write also creates ``.hubshelf/.gitignore``. A file that cannot be written (a read-only
    folder, a full disk) is logged and skipped, never raised: the operation that called this
    already happened, and an older or missing base only makes the next push more cautious."""
    if not updates:
        return
    bases = load_bases(root)
    if all(bases.get(relative_path) == base for relative_path, base in updates.items()):
        return
    bases.update(updates)
    path = state_path(root)
    files = {relative_path: asdict(bases[relative_path]) for relative_path in sorted(bases)}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ignore = path.parent / ".gitignore"
        if not ignore.exists():
            ignore.write_text(
                "# hubshelf's per-machine state; never commit it.\n*\n", encoding="utf-8"
            )
        write_text_atomic(path, json.dumps({"files": files}, indent=1) + "\n")
    except OSError as exc:
        logger.warning(
            f"{path} not saved ({type(exc).__name__}); until it is, the files involved may show as "
            "changed here and on the Hub"
        )
