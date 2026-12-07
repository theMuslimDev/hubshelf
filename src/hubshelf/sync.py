"""The sync rules: how one file's local copy, Hub copy and base version give its state.

The base is the Hub version this machine last fetched, pushed or found equal (see
``hubshelf.state``). Comparing both copies with it tells "I changed it" from "they changed it":

    here vs base      Hub vs base         state            push
    same              same                in_sync          nothing to do
    changed           same                local_newer      uploads it
    same              changed             remote_changed   never uploads it (fetch --update)
    changed           changed             diverged         refuses unless forced
    differs, no base                      diverged         refuses unless forced
    present           deleted on the Hub  remote_deleted   refuses unless forced

A file only here with no base is ``local_only``, only on the Hub ``remote_only``, and on neither
``missing``. These functions read local files (through ``digest``, so a caller can share hashes)
and never touch the network. Standard library only.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from hubshelf.results import (
    DIVERGED,
    IN_SYNC,
    LOCAL_NEWER,
    LOCAL_ONLY,
    MISSING,
    REMOTE_CHANGED,
    REMOTE_DELETED,
    REMOTE_ONLY,
    FileStatus,
    RemoteFile,
    SyncState,
)
from hubshelf.state import Base

ADVICE: dict[SyncState, str] = {
    REMOTE_CHANGED: 'use "hubshelf fetch --update" (fetch(..., update=True)) to take it',
    DIVERGED: "push with --force (force=True) to overwrite the Hub copy, or move yours aside and "
    "fetch",
    REMOTE_DELETED: "push with --force (force=True) to upload it again, or delete it here",
}


def short_hash(value: str | None) -> str | None:
    """The first 12 characters of a hash, for display."""
    return value[:12] if value else None


def sync_state(
    local: Path, remote_file: RemoteFile, base: Base | None, digest: Callable[[Path], str]
) -> SyncState:
    """``local_newer``, ``remote_changed`` or ``diverged`` for a file whose local and Hub copies
    differ, judged against this machine's base version."""
    if base is None:
        return DIVERGED
    local_changed = not (local.stat().st_size == base.size and digest(local) == base.sha256)
    remote_changed = not base.matches(remote_file)
    if local_changed and not remote_changed:
        return LOCAL_NEWER
    if remote_changed and not local_changed:
        return REMOTE_CHANGED
    return DIVERGED


def conflict_note(state: SyncState, base: Base | None) -> str:
    """Why a file in a conflict state (``remote_changed``, ``diverged``, ``remote_deleted``) is not
    simply pushed."""
    if state == REMOTE_CHANGED:
        return "changed on the Hub since this machine's last fetch or push, not here"
    if state == REMOTE_DELETED:
        return "deleted on the Hub since this machine's last fetch or push"
    if base is None:
        return "differs from the Hub and was never fetched or pushed from this machine"
    return "changed here and on the Hub since this machine's last fetch or push"


def status_row(
    relative_path: str,
    local: Path,
    remote_file: RemoteFile | None,
    base: Base | None,
    digest: Callable[[Path], str],
) -> tuple[FileStatus, str | None]:
    """One status row, and the local sha256 when it was computed (``digest`` hashes a file)."""
    has_local = local.is_file()
    size = local.stat().st_size if has_local else None
    if remote_file is None:
        if not has_local:
            return FileStatus(relative_path, MISSING), None
        if base is not None:  # this machine saw it on the Hub: someone deleted it there
            note = conflict_note(REMOTE_DELETED, base)
            return FileStatus(relative_path, REMOTE_DELETED, size, note=note), None
        return FileStatus(relative_path, LOCAL_ONLY, size), None  # no hash just for display
    remote_hash = short_hash(remote_file.sha256 or remote_file.blob_id)
    if not has_local:
        return FileStatus(
            relative_path, REMOTE_ONLY, None, remote_file.size, None, remote_hash
        ), None
    local_sha256 = digest(local) if size == remote_file.size else None
    if remote_file.matches(local, lambda: local_sha256 or digest(local)):
        state, note = IN_SYNC, ""
    else:
        state = sync_state(local, remote_file, base, digest)
        note = "" if state == LOCAL_NEWER else conflict_note(state, base)
    row = FileStatus(
        relative_path, state, size, remote_file.size, short_hash(local_sha256), remote_hash, note
    )
    return row, local_sha256
