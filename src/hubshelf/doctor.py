"""``hubshelf doctor``: read-only checks that tell you when your setup is wrong, not hubshelf.

Each check is a plain function returning one ``Check`` line (or a list): PASS, WARN, FAIL or INFO,
a short detail, and for a problem the command that fixes it. ``run_checks`` runs them in order for
a project; ``render`` turns them into the checklist and ``exit_code`` is 1 when any line is FAIL
(warnings never fail it). The doctor changes nothing, and no line holds a token value: the token
check reports variable names only. Standard library only.
"""

from __future__ import annotations

import importlib.metadata
import shutil
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from hubshelf import env
from hubshelf.config import Config, ConfigError, load_config
from hubshelf.hub import HubStore, Repo

type Status = Literal["PASS", "WARN", "FAIL", "INFO"]
PASS: Status = "PASS"  # noqa: S105 - a check status, not a password
WARN: Status = "WARN"
FAIL: Status = "FAIL"
INFO: Status = "INFO"
MARKS: dict[Status, str] = {PASS: "✓", WARN: "!", FAIL: "✗", INFO: "i"}
PLAIN_MARKS: dict[Status, str] = {PASS: "+", WARN: "!", FAIL: "x", INFO: "i"}
MIN_PYTHON = (3, 13)


@dataclass(frozen=True)
class Check:
    """One checklist line: name, status, detail, and for a problem the command that fixes it."""

    name: str
    status: Status
    detail: str
    fix: str | None = None


def check_python(minimum: tuple[int, int], version: tuple[int, ...] | None = None) -> Check:
    """PASS when the running Python is at least ``minimum``."""
    have = version or tuple(sys.version_info[:3])
    ok = have[:2] >= minimum
    want = ".".join(map(str, minimum))
    fix = (
        None
        if ok
        else f"use Python {want} or newer, e.g. conda create -n hubshelf python={want}, or "
        f"python{want} -m venv .venv"
    )
    return Check(
        "python", PASS if ok else FAIL, f"{'.'.join(map(str, have))} (need >= {want})", fix
    )


def check_package(name: str, *, optional_for: str | None = None) -> Check:
    """PASS with the installed version; when missing, FAIL, or INFO for an ``optional_for``
    package."""
    try:
        return Check(name, PASS, importlib.metadata.version(name))
    except importlib.metadata.PackageNotFoundError:
        if optional_for:
            fix = f"pip install 'hubshelf[{name}]'"
            return Check(name, INFO, f"not installed (only {optional_for} need it)", fix)
        return Check(name, FAIL, "not installed", f"pip install {name} (or reinstall hubshelf)")


def check_config(config: Config | None, error: str | None) -> Check:
    """PASS with the file's path, or FAIL with the reason it could not be read."""
    if config is None:
        fix = "create hubshelf.toml in your project folder (see the README)"
        return Check("config", FAIL, error or "no hubshelf.toml", fix)
    return Check("config", PASS, str(config.path))


def check_env_file(path: Path) -> Check:
    """INFO / PASS / FAIL for the ``.env`` file: present, and (on POSIX) for the owner only."""
    if not path.is_file():
        fix = "create it with your HF_TOKEN_<REPO>=... lines, then chmod 600 .env (see the README)"
        return Check(".env", INFO, f"no file at {path}", fix)
    if env.refuses(path):
        detail = (
            f"{path} is readable or writable by group or others; hubshelf will not read tokens "
            "from it"
        )
        return Check(".env", FAIL, detail, f"chmod 600 {path}")
    return Check(".env", PASS, f"{path} found")


def check_tokens(
    repos: Iterable[Repo], path: Path | None = None, environ: Mapping[str, str] | None = None
) -> list[Check]:
    """One line per repo: which variable name supplies its token (names only, never values). A
    repo's ``token_variable`` replaces the ``HF_TOKEN_<NAME>`` name, as in the store. A token found
    only in a ``.env`` the store refuses (see ``check_env_file``) is a FAIL."""
    out: list[Check] = []
    env_file = path or env.default_path()
    for repo in repos:
        names = env.token_names(repo.repo_id, repo.token_variable)
        found = env.present_variables(names, path, environ)
        first = next((n for n in names if n in found), None)
        if first and found[first] == ".env" and env.refuses(env_file):
            detail = f"{first} only in {env_file}, which is refused (see .env above)"
            out.append(Check(f"token {repo.repo_id}", FAIL, detail, f"chmod 600 {env_file}"))
        elif first:
            out.append(Check(f"token {repo.repo_id}", PASS, f"{first} from {found[first]}"))
        else:
            detail = f"none of {', '.join(names)} is set"
            out.append(Check(f"token {repo.repo_id}", WARN, detail, f"add {names[0]}=... to .env"))
    return out


def check_disk(
    path: Path,
    warn_gb: float = 15.0,
    fail_gb: float = 5.0,
    usage: Callable[[Path], Any] = shutil.disk_usage,
) -> Check:
    """PASS / WARN / FAIL by free disk space at ``path`` (the nearest existing parent is used)."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = usage(probe).free / 1024**3
    status = FAIL if free < fail_gb else WARN if free < warn_gb else PASS
    fix = None if status == PASS else "free disk space, or push finished artifacts and run cleanup"
    return Check("disk", status, f"{free:.1f} GB free at {path}", fix)


def check_repos(store: HubStore) -> list[Check]:
    """Online check: each configured repo is reachable and private (one read-only call each)."""
    out: list[Check] = []
    for probe in store.probe():
        name = f"repo {probe.repo_id}"
        if probe.error:
            fix = "check the token variable name and your connection"
            out.append(Check(name, FAIL, f"not reachable ({probe.error})", fix))
        elif probe.private is not True:
            out.append(Check(name, WARN, "not private; push refuses it", "make the repo private"))
        else:
            out.append(Check(name, PASS, "reachable, private"))
    return out


def run_checks(
    config_path: Path | None = None, *, online: bool = False, store: HubStore | None = None
) -> list[Check]:
    """The ``hubshelf doctor`` checks: Python, ``huggingface_hub``, ``safetensors``, the config
    file, the ``.env`` next to it, a token per repo and free disk; with ``online`` also each repo
    (``store`` lets a test supply a fake Hub)."""
    try:
        config, error = load_config(config_path), None
    except ConfigError as exc:
        config, error = None, str(exc)
    env_path = env.default_path(config.path.resolve().parent if config else None)
    checks = [
        check_python(MIN_PYTHON),
        check_package("huggingface_hub"),
        check_package("safetensors", optional_for="the weights helpers"),
        check_config(config, error),
        check_env_file(env_path),
    ]
    if config is not None:
        # one line per (repo id, token variable): two routes to the same repo share a token
        repos = {(r.repo_id, r.token_variable): r for r in config.repos.values()}
        checks += check_tokens(repos.values(), env_path)
    checks.append(check_disk(config.root if config else Path.cwd()))
    if online and config is not None:
        checks += check_repos(store or HubStore.from_config(config.path))
    return checks


def _marks() -> dict[Status, str]:
    """Ticks and crosses when standard output can show them, else plain ASCII."""
    try:
        "".join(MARKS.values()).encode(sys.stdout.encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return PLAIN_MARKS
    return MARKS


def render(checks: Sequence[Check], marks: Mapping[Status, str] | None = None) -> list[str]:
    """The checklist: one line per check, the fix under each WARN or FAIL, and a summary."""
    marks = marks or _marks()
    lines = ["hubshelf doctor (read-only)", ""]
    width = max((len(c.name) for c in checks), default=0)
    for c in checks:
        lines.append(f"[{marks[c.status]}] {c.name:<{width}}  {c.detail}")
        if c.fix and c.status in (WARN, FAIL):
            lines.append(f"    {'':<{width}}  fix: {c.fix}")
    count = {s: sum(c.status == s for c in checks) for s in (PASS, WARN, FAIL, INFO)}
    lines += ["", f"{count[PASS]} PASS, {count[WARN]} WARN, {count[FAIL]} FAIL, {count[INFO]} INFO"]
    issues = count[WARN] + count[FAIL]
    lines.append(f"{issues} issue(s) found." if issues else "No issues found.")
    return lines


def exit_code(checks: Sequence[Check]) -> int:
    """1 when any check is FAIL, else 0."""
    return 1 if any(c.status == FAIL for c in checks) else 0
