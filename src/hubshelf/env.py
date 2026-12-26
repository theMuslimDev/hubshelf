"""Hugging Face tokens from the process environment or a gitignored ``.env`` file.

The ``.env`` file holds ``KEY=VALUE`` lines: ``#`` comments, blank lines, optional single or double
quotes around the value, and an optional leading ``export``. Its default location is
``$HUBSHELF_ENV``, else ``.env`` next to ``hubshelf.toml`` (``./.env`` without a config).
Run ``chmod 600 .env`` after creating it; the repository's ``.env.example`` is a template.
On POSIX a file that group or others can read or write is refused (``InsecureEnvFileError``),
because anyone who can read it can use the token and anyone who can write it can swap it.

``token_for(repo_id)`` returns the first non-empty value of, in this order::

    HF_TOKEN_<NAME>        (the repo name upper-cased, see ``token_variable``)
    HF_TOKEN
    HUGGING_FACE_HUB_TOKEN

For each name the process environment wins over the file. ``None`` means nothing was found: callers
pass ``token=None`` to ``huggingface_hub`` so its own stored login keeps working. A token value is
never logged or printed; ``missing_message`` names only the variables that were looked for. Standard
library only.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

ENV_FILE_ENV = "HUBSHELF_ENV"
GENERIC_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


class InsecureEnvFileError(PermissionError):
    """The ``.env`` file can be read or written by group or others, so its tokens are not used."""


def default_path(folder: Path | None = None) -> Path:
    """``$HUBSHELF_ENV`` if set, else ``.env`` in ``folder`` (default: the current folder)."""
    chosen = os.environ.get(ENV_FILE_ENV)
    return Path(chosen).expanduser() if chosen else (folder or Path.cwd()) / ".env"


def _parse_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[len("export ") :].lstrip()
    key, sep, value = line.partition("=")
    key, value = key.strip(), value.strip()
    if not sep or not key:
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return key, value


def _read(path: Path) -> dict[str, str]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    pairs = (_parse_line(line) for line in text.splitlines())
    return dict(p for p in pairs if p is not None)


def refuses(path: Path) -> bool:
    """True when ``path`` exists and, on POSIX, group or others may read or write it, so
    ``load_env`` will not use it."""
    return sys.platform != "win32" and path.is_file() and bool(path.stat().st_mode & 0o077)


def load_env(path: Path | None = None) -> dict[str, str]:
    """Key/value pairs of the ``.env`` file (empty when it does not exist).

    On POSIX, raises ``InsecureEnvFileError`` when group or others can read or write the file (see
    ``refuses``). No permission check on Windows.
    """
    path = path or default_path()
    if not path.is_file():
        return {}
    if refuses(path):
        mode = path.stat().st_mode & 0o777
        raise InsecureEnvFileError(
            f"{path} is readable or writable by other users (mode {mode:03o}). Anyone who can "
            f"read it can use your Hugging Face token, so hubshelf will not read tokens from it. "
            f"Fix: chmod 600 {path}. Run `hubshelf doctor` to check your setup."
        )
    return _read(path)


def present_variables(
    names: tuple[str, ...], path: Path | None = None, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Which of ``names`` have a non-empty value, as ``{name: "environment" | ".env"}``; values are
    never returned."""
    environ = os.environ if environ is None else environ
    from_file = _read(path or default_path())
    return {
        n: ("environment" if environ.get(n) else ".env")
        for n in names
        if environ.get(n) or from_file.get(n)
    }


def token_variable(repo_id: str) -> str:
    """``HF_TOKEN_<NAME>`` for a repo id: the part after the slash, upper-cased, other character
    runs replaced by ``_``."""
    name = repo_id.rsplit("/", 1)[-1]
    return "HF_TOKEN_" + re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()


def token_names(repo_id: str, variable: str | None = None) -> tuple[str, ...]:
    """Variable names ``token_for`` looks for, in order (``variable`` replaces the name derived from
    the repo)."""
    return (variable or token_variable(repo_id), *GENERIC_VARIABLES)


def token_for(repo_id: str, path: Path | None = None, *, variable: str | None = None) -> str | None:
    """Token for ``repo_id`` (see the module docstring for the lookup order), or ``None``."""
    file_values = load_env(path)
    for name in token_names(repo_id, variable):
        value = os.environ.get(name) or file_values.get(name)
        if value:
            return value
    return None


def missing_message(repo_id: str, path: Path | None = None, variable: str | None = None) -> str:
    """Why no token was found: the variable names looked for, in the environment and in the ``.env``
    file."""
    names = ", ".join(token_names(repo_id, variable))
    where = path or default_path()
    return f"no token for {repo_id}: set one of {names} in the environment or in {where}"
