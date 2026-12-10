"""The ``hubshelf`` command: ``doctor``, ``status``, ``push``, ``fetch``, ``verify``, ``cleanup``
and ``prune-pointers``.

Everything is read from ``hubshelf.toml`` (see ``hubshelf.config``) and done by the same library
code a script would call; this module only parses arguments, turns results into lines like
``git status`` (the ``render_*`` functions, pure so they are easy to test), prints and chooses the
exit code. It is the one module that writes to the terminal. Paths on the command line are relative
to the current folder and must lie under the configured root. Exit code 0 means success, 1 that the
operation failed, 2 that the command line or the configuration is wrong.

``hubshelf doctor [--online]`` runs the checks in ``hubshelf.doctor``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from hubshelf import doctor, interrupt
from hubshelf.config import ConfigError
from hubshelf.hub import HubStore
from hubshelf.results import (
    CONFLICTS,
    DIVERGED,
    IN_SYNC,
    LOCAL_NEWER,
    LOCAL_ONLY,
    REMOTE_CHANGED,
    REMOTE_DELETED,
    REMOTE_ONLY,
    UNKNOWN,
    FetchResult,
    FileStatus,
    PointerPruneResult,
    PushResult,
    StatusReport,
)

DOCTOR_HINT = 'Run "hubshelf doctor" to check your setup.'


class _StderrHandler(logging.Handler):
    """Writes library log lines to whatever standard error is when they are emitted."""

    def emit(self, record: logging.LogRecord) -> None:
        sys.stderr.write(f"hubshelf: {record.levelname.lower()}: {record.getMessage()}\n")


_handler = _StderrHandler()


def _show_library_logs(verbose: bool) -> None:
    logger = logging.getLogger("hubshelf")
    if _handler not in logger.handlers:
        logger.addHandler(_handler)
    logger.setLevel(logging.INFO if verbose else logging.WARNING)


def _write(lines: Sequence[str]) -> None:
    sys.stdout.write("\n".join(lines) + "\n")


def _error(message: str, hint: str | None = DOCTOR_HINT) -> int:
    sys.stderr.write(f"hubshelf: error: {message}\n")
    if hint:
        sys.stderr.write(f"{hint}\n")
    return 2


INDENT = "    "


def _section(title: str, hint: str | None, items: Sequence[str]) -> list[str]:
    lines = [title]
    if hint:
        lines.append(f"  ({hint})")
    lines += [f"{INDENT}{item}" for item in items]
    return [*lines, ""]


def _rows(report: StatusReport, *states: str) -> list[FileStatus]:
    return [r for r in report.rows if r.state in states]


def render_status(report: StatusReport) -> list[str]:
    """The ``hubshelf status`` text: what to push, what changed on the Hub, what lives only on the
    Hub, strays, stale pointers and anything that could not be checked."""
    lines: list[str] = []
    to_push = _rows(report, LOCAL_ONLY, LOCAL_NEWER)
    if to_push:
        width = max(len(r.relative_path) for r in to_push)
        items = [
            f"{r.relative_path:<{width}}  {'new here' if r.state == LOCAL_ONLY else 'differs'}"
            for r in to_push
        ]
        lines += _section("To push (new or changed here):", 'use "hubshelf push"', items)
    remote_changed = _rows(report, REMOTE_CHANGED)
    if remote_changed:
        lines += _section(
            "Changed on the Hub, not here:",
            'use "hubshelf fetch --update" to take them',
            [r.relative_path for r in remote_changed],
        )
    diverged = _rows(report, DIVERGED)
    if diverged:
        lines += _section(
            "Changed here and on the Hub (push refuses these):",
            '"hubshelf push --force" overwrites the Hub copy',
            [f"{r.relative_path}  {r.note}".rstrip() for r in diverged],
        )
    deleted = _rows(report, REMOTE_DELETED)
    if deleted:
        lines += _section(
            "Deleted on the Hub (push refuses these):",
            '"hubshelf push --force" uploads them again',
            [r.relative_path for r in deleted],
        )
    remote_only = _rows(report, REMOTE_ONLY)
    if remote_only:
        lines += _section(
            "On the Hub only:",
            'use "hubshelf fetch PATH" to bring one here',
            [r.relative_path for r in remote_only],
        )
    if report.untracked:
        lines += _section(
            "Untracked (match no key, never uploaded):",
            "add a key to hubshelf.toml to track one",
            report.untracked,
        )
    if report.stale_pointers:
        lines += _section(
            "Stale pointers (the file is gone from the Hub):",
            'use "hubshelf prune-pointers" to list and remove them',
            report.stale_pointers,
        )
    unknown = _rows(report, UNKNOWN)
    if unknown:
        lines += _section(
            "Could not be checked:",
            'run "hubshelf doctor" to see why',
            [f"{r.relative_path}  {r.note}".rstrip() for r in unknown],
        )
    in_sync = len(_rows(report, IN_SYNC))
    if not to_push and not unknown and not _rows(report, *CONFLICTS):
        lines.append("Nothing to push." + (f" {in_sync} file(s) in sync." if in_sync else ""))
    elif in_sync:
        lines.append(f"{in_sync} file(s) in sync.")
    return _trim(lines)


def render_push(result: PushResult) -> list[str]:
    """The ``hubshelf push`` text."""
    lines: list[str] = []
    if result.ok:
        if result.pushed:
            lines.append(f"Pushed {len(result.pushed)} file(s):")
            lines += [f"{INDENT}{p}" for p in result.pushed]
        else:
            lines.append("Nothing to push.")
        if result.cleaned:
            lines.append(
                f"Removed {len(result.cleaned)} local file(s); a pointer was left for each:"
            )
            lines += [f"{INDENT}{p}" for p in result.cleaned]
        return lines
    lines.append("Push failed:")
    lines += [f"{INDENT}{e}" for e in result.errors]
    if result.pushed:
        lines.append(f"Uploaded before the failure ({len(result.pushed)} file(s)):")
        lines += [f"{INDENT}{p}" for p in result.pushed]
    return lines


def render_verify(result: PushResult) -> list[str]:
    """The ``hubshelf verify`` text."""
    lines: list[str] = []
    if result.verified:
        lines.append(f"{len(result.verified)} file(s) equal to their Hub copy.")
    if result.errors:
        lines += ["Not verified:", *(f"{INDENT}{e}" for e in result.errors)]
    return lines or ["No tracked files here."]


def render_cleanup(result: PushResult) -> list[str]:
    """The ``hubshelf cleanup`` text."""
    lines: list[str] = []
    if result.cleaned:
        lines.append(f"Removed {len(result.cleaned)} local file(s); a pointer was left for each:")
        lines += [f"{INDENT}{p}" for p in result.cleaned]
    if result.errors:
        lines += ["Kept (not verified against the Hub):", *(f"{INDENT}{e}" for e in result.errors)]
    return lines or ["Nothing to clean up."]


def render_fetch(result: FetchResult) -> list[str]:
    """The ``hubshelf fetch`` text."""
    if not result.ok:
        lines = ["Fetch failed:", f"{INDENT}{result.error or 'unknown error'}"]
        if result.downloaded:
            lines.append(f"Fetched before the failure ({len(result.downloaded)} file(s)):")
            lines += [f"{INDENT}{p}" for p in result.downloaded]
        return lines
    if not result.downloaded:
        return ["Nothing to fetch: the files are already here."]
    return [
        f"Fetched {len(result.downloaded)} file(s):",
        *(f"{INDENT}{p}" for p in result.downloaded),
    ]


def render_prune(result: PointerPruneResult, dry_run: bool) -> list[str]:
    """The ``hubshelf prune-pointers`` text."""
    if not result.ok:
        return ["Nothing removed:", *(f"{INDENT}{e}" for e in result.errors)]
    if not result.stale:
        return ["No stale pointers."]
    if dry_run:
        return [
            f"{len(result.stale)} stale pointer(s) (the file is gone from the Hub):",
            *(f"{INDENT}{p}" for p in result.stale),
            'Run "hubshelf prune-pointers --yes" to remove them.',
        ]
    return [
        f"Removed {len(result.removed)} stale pointer(s):",
        *(f"{INDENT}{p}" for p in result.removed),
    ]


def _trim(lines: list[str]) -> list[str]:
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hubshelf", description="Keyed artifacts on the Hub.")
    parser.add_argument("--config", type=Path, help="the hubshelf.toml to use (default: nearest)")
    parser.add_argument("-v", "--verbose", action="store_true", help="also show info messages")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    doctor_command = commands.add_parser("doctor", help="check this machine and project")
    doctor_command.add_argument(
        "--online", action="store_true", help="also check that each repo is reachable and private"
    )
    status = commands.add_parser("status", help="what to push, strays and stale pointers")
    status.add_argument("paths", nargs="*", type=Path, help="limit to these files or folders")
    status.add_argument(
        "--remote",
        action="store_true",
        help="also list tracked files that are on the Hub but not here",
    )
    push = commands.add_parser("push", help="upload the tracked files that are new or different")
    push.add_argument("paths", nargs="*", type=Path, help="limit to these files or folders")
    push.add_argument("-m", "--message", help="commit message")
    push.add_argument(
        "--cleanup", action="store_true", help="delete verified local files, leaving pointers"
    )
    push.add_argument(
        "--force",
        action="store_true",
        help="keep your version of files changed here and on the Hub, or deleted there (never"
        " reverts the Hub's own changes)",
    )
    fetch = commands.add_parser("fetch", help="download files (or bring back pointer files)")
    fetch.add_argument(
        "paths", nargs="*", type=Path, help="the files to fetch (with --update: default all)"
    )
    fetch.add_argument(
        "--update",
        action="store_true",
        help="also replace files that changed on the Hub but not here",
    )
    fetch.add_argument(
        "--latest",
        action="store_true",
        help="take the Hub's current version, not the one a pointer records",
    )
    verify = commands.add_parser("verify", help="compare the tracked files here with the Hub")
    verify.add_argument("paths", nargs="*", type=Path, help="limit to these files or folders")
    cleanup = commands.add_parser(
        "cleanup", help="free disk: remove files verified on the Hub, leaving pointers"
    )
    cleanup.add_argument("paths", nargs="*", type=Path, help="limit to these files or folders")
    prune = commands.add_parser("prune-pointers", help="remove pointers whose file left the Hub")
    prune.add_argument("--yes", action="store_true", help="remove them (default: only list)")
    return parser


def _under_root(store: HubStore, paths: Sequence[Path]) -> list[Path]:
    """The paths as paths under the store's root; raises ``ValueError`` for one outside it."""
    root = store.registry.root
    inside: list[Path] = []
    for path in paths:
        try:
            inside.append(root / path.expanduser().resolve().relative_to(root.resolve()))
        except ValueError:
            raise ValueError(f"{path} is outside the root {root}") from None
    return inside


def _run(argv: Sequence[str] | None, store: HubStore | None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    _show_library_logs(args.verbose)
    if args.command == "doctor":
        checks = doctor.run_checks(args.config, online=args.online, store=store)
        _write(doctor.render(checks))
        return doctor.exit_code(checks)
    try:
        store = store or HubStore.from_config(args.config)
    except ConfigError as exc:
        return _error(str(exc))
    try:
        paths = _under_root(store, args.paths) if getattr(args, "paths", None) else None
    except ValueError as exc:
        return _error(str(exc), hint=None)
    if args.command == "status":
        status = store.status_report(paths, remote=args.remote)
        _write(render_status(status))
        if any(row.state == UNKNOWN for row in status.rows):  # the Hub could not be compared
            sys.stderr.write(f"{DOCTOR_HINT}\n")
            return 1
        return 0
    if args.command == "push":
        pushed = store.push_tracked(
            paths, message=args.message, cleanup=args.cleanup, force=args.force
        )
        _write(render_push(pushed))
        if not pushed.ok:
            sys.stderr.write(f"{DOCTOR_HINT}\n")
        return 0 if pushed.ok else 1
    if args.command == "fetch":
        if not paths and not args.update:
            parser.error("fetch needs at least one path (or --update for every tracked file)")
        fetched = store.fetch_tracked(paths, enable=True, latest=args.latest, update=args.update)
        _write(render_fetch(fetched))
        if not fetched.ok:
            sys.stderr.write(f"{DOCTOR_HINT}\n")
        return 0 if fetched.ok else 1
    if args.command == "verify":
        verified = store.verify_tracked(paths)
        _write(render_verify(verified))
        return 0 if verified.ok else 1
    if args.command == "cleanup":
        cleaned = store.cleanup_tracked(paths)
        _write(render_cleanup(cleaned))
        return 0 if not cleaned.errors else 1
    pruned = store.prune_pointers(dry_run=not args.yes)
    _write(render_prune(pruned, dry_run=not args.yes))
    return 0 if pruned.ok else 1


def main(argv: Sequence[str] | None = None, *, store: HubStore | None = None) -> int:
    """Run the command line and return its exit code. Ctrl+C ends with one line and status 130.
    ``store`` lets a test supply a store with a fake Hub."""
    return interrupt.run_main(lambda: _run(argv, store))
