"""Result objects returned by ``HubStore``: plain dataclasses, no behaviour that touches the
network.

``HubStore`` never raises on network, auth or Hub errors. It returns one of these with ``ok=False``
(or ``unknown`` states) and the reason in ``error`` / ``errors``. A script that should stop on
failure calls ``raise_for_error()``: ``store.push(...).raise_for_error()`` raises ``HubError`` with
the reasons, and returns the result when it is ``ok``. Standard library only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, Self

from hubshelf.hashing import git_blob_sha1, same_content, sha256

SyncState = Literal[
    "in_sync",
    "local_newer",
    "remote_changed",
    "diverged",
    "remote_deleted",
    "remote_only",
    "local_only",
    "missing",
    "unknown",
]
IN_SYNC: Final = "in_sync"
LOCAL_NEWER: Final = "local_newer"  # changed here since the base, the Hub still has it: push it
REMOTE_CHANGED: Final = "remote_changed"  # changed on the Hub since the base, not here: update
DIVERGED: Final = "diverged"  # changed in both places, or differing with no base: needs force
REMOTE_DELETED: Final = "remote_deleted"  # here with a base, gone from the Hub: needs force
REMOTE_ONLY: Final = "remote_only"
LOCAL_ONLY: Final = "local_only"  # here, never on the Hub as far as this machine knows
MISSING: Final = "missing"
UNKNOWN: Final = "unknown"
CONFLICTS = (REMOTE_CHANGED, DIVERGED, REMOTE_DELETED)  # states push refuses unless forced


class HubError(RuntimeError):
    """A fetch, push, verify or pointer prune did not succeed; the message holds the reasons."""


def _raise_unless_ok(ok: bool, reasons: Sequence[str], operation: str) -> None:
    if not ok:
        raise HubError(f"{operation} failed: " + ("; ".join(reasons) or "no reason given"))


@dataclass(frozen=True)
class RemoteFile:
    """What the Hub reports for a file: size and either the LFS sha256 or (small files) the git blob
    id."""

    size: int
    sha256: str | None
    blob_id: str | None

    def matches(self, path: Path, digest: Callable[[], str] | None = None) -> bool:
        """True when ``path`` has this size and content hash (``digest`` overrides the sha256
        computation)."""
        return same_content(
            self.size,
            self.sha256,
            self.blob_id,
            path.stat().st_size,
            digest or (lambda: sha256(path)),
            lambda: git_blob_sha1(path.read_bytes()),
        )


@dataclass
class FetchResult:
    """Outcome of ``fetch``: the local path, whether everything is present, and what came from the
    Hub. ``revisions`` and ``sha256`` map each downloaded root-relative path to the commit it was
    downloaded at and its sha256; files from different repos (or pinned by a pointer) can come
    from different commits."""

    path: Path | None
    ok: bool
    downloaded: list[str] = field(default_factory=list[str])
    revisions: dict[str, str | None] = field(default_factory=dict[str, str | None])
    sha256: dict[str, str] = field(default_factory=dict[str, str])
    error: str | None = None

    def input_record(self) -> dict[str, dict[str, str | None]]:
        """``{root-relative path: {"sha256", "revision"}}`` for every downloaded file, to store as
        the input of the next step in a completion marker."""
        return {
            relative_path: {
                "sha256": self.sha256.get(relative_path),
                "revision": self.revisions.get(relative_path),
            }
            for relative_path in self.downloaded
        }

    def raise_for_error(self) -> Self:
        """``self`` when ``ok``, else raises ``HubError`` with ``error``."""
        _raise_unless_ok(self.ok, [self.error] if self.error else [], "fetch")
        return self


@dataclass
class PushResult:
    """Outcome of ``push`` / ``verify``: ``verified`` maps root-relative path to the sha256 found
    equal on the Hub, ``revisions`` to the commit of its repo it was compared with."""

    ok: bool
    pushed: list[str] = field(default_factory=list[str])
    verified: dict[str, str] = field(default_factory=dict[str, str])
    revisions: dict[str, str | None] = field(default_factory=dict[str, str | None])
    errors: list[str] = field(default_factory=list[str])
    cleaned: list[str] = field(default_factory=list[str])

    def raise_for_error(self) -> Self:
        """``self`` when ``ok``, else raises ``HubError`` with ``errors``."""
        _raise_unless_ok(self.ok, self.errors, "push or verify")
        return self


@dataclass
class PointerPruneResult:
    """Outcome of ``prune_pointers``: ``stale`` are the pointer files (root-relative) whose Hub copy
    is gone, ``removed`` those actually deleted. ``ok`` is false when any pointer could not be
    checked; nothing is removed then."""

    ok: bool
    stale: list[str] = field(default_factory=list[str])
    removed: list[str] = field(default_factory=list[str])
    errors: list[str] = field(default_factory=list[str])

    def raise_for_error(self) -> Self:
        """``self`` when ``ok``, else raises ``HubError`` with ``errors``."""
        _raise_unless_ok(self.ok, self.errors, "prune_pointers")
        return self


@dataclass(frozen=True)
class FileStatus:
    """One row of ``status``: ``state`` plus sizes and short hashes (``None`` when unknown or not
    computed)."""

    relative_path: str
    state: SyncState
    local_size: int | None = None
    remote_size: int | None = None
    local_hash: str | None = None
    remote_hash: str | None = None
    note: str = ""


@dataclass
class StatusReport:
    """What ``HubStore.status_report`` found, like ``git status``: a row per tracked file or
    pointer, the files under a routed folder that match no key, and the pointers whose file is gone
    from the Hub."""

    rows: list[FileStatus] = field(default_factory=list[FileStatus])
    untracked: list[str] = field(default_factory=list[str])
    stale_pointers: list[str] = field(default_factory=list[str])

    def to_push(self, force: bool = False) -> list[str]:
        """Root-relative paths of the rows that exist only here or changed here; with ``force``
        also those changed here and on the Hub (``diverged``) and those deleted on the Hub since
        this machine saw them (``remote_deleted``). A file changed only on the Hub
        (``remote_changed``) is never listed: there is nothing of this machine's to keep."""
        states = (LOCAL_ONLY, LOCAL_NEWER, *((DIVERGED, REMOTE_DELETED) if force else ()))
        return [r.relative_path for r in self.rows if r.state in states]

    def conflicts(self) -> list[FileStatus]:
        """The rows whose push would overwrite newer Hub data (``remote_changed``, ``diverged``)
        or undo a deletion on the Hub (``remote_deleted``)."""
        return [r for r in self.rows if r.state in CONFLICTS]


@dataclass(frozen=True)
class RepoProbe:
    """What one read-only ``repo_info`` call says about a repo: ``error`` is set when it could not
    be read."""

    repo_id: str
    repo_type: str
    private: bool | None = None
    error: str | None = None
