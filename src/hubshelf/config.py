"""Project configuration: one ``hubshelf.toml`` that holds the whole setup.

The file names the root folder, the keys (path templates) and the Hub repos, so the setup lives in
one place and is shared by your scripts and the command line::

    root = "artifacts"                  # relative to this file; default: the file's folder

    [keys]
    "results.sweep" = "results/sweep_seed{seed}.csv"
    "model.best" = { path = "models/{run}/best.safetensors", sidecars = [".json"] }
    "sweep.csv" = { path = "sweeps/s{seed}.csv", fields = { seed = "[0-9]+" }, marker = false }

    [repos.models]                      # the label is the route unless ``route`` is given
    repo_id = "you/my-models"
    type = "model"                      # model (default), dataset or space
    strip_prefix = true                 # models/a/b.safetensors is stored as a/b.safetensors

    [settings]
    allow_public = false
    max_push_files = 100

A key's ``fields`` give a regular expression per placeholder (they decide which files count as
tracked, see ``hubshelf.registry``), and ``marker = false`` keeps its ``.done`` marker local; by
default the marker is pushed with the file.

``HubStore.from_config()`` builds the store from it. The file is found in the current folder or the
nearest parent, or at ``$HUBSHELF_CONFIG``. Every mistake raises ``ConfigError`` naming the file and
the offending entry. Standard library only.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, get_args

from hubshelf.hub import MAX_PUSH_FILES, Repo, RepoType
from hubshelf.registry import Entry, Registry

CONFIG_NAME = "hubshelf.toml"
CONFIG_ENV = "HUBSHELF_CONFIG"
REPO_TYPES: tuple[str, ...] = get_args(RepoType)


class ConfigError(Exception):
    """The configuration file is missing or wrong; the message says where and why."""


@dataclass(frozen=True)
class Config:
    """The parsed ``hubshelf.toml``: where it is, the root folder, the keys, the repos by route and
    the settings."""

    path: Path
    root: Path
    keys: Mapping[str, Entry]
    repos: Mapping[str, Repo]
    allow_public: bool = False
    max_push_files: int = MAX_PUSH_FILES

    def registry(self) -> Registry:
        """A ``Registry`` of the keys under the root."""
        return Registry(self.keys, self.root)


def find_config(start: Path | None = None) -> Path | None:
    """The nearest ``hubshelf.toml`` in ``start`` (default: the current folder) or a parent, or
    ``None``."""
    folder = (start or Path.cwd()).resolve()
    for candidate in (folder, *folder.parents):
        path = candidate / CONFIG_NAME
        if path.is_file():
            return path
    return None


def load_config(path: Path | None = None) -> Config:
    """Read and check the configuration file.

    Without ``path`` the file is ``$HUBSHELF_CONFIG`` or the nearest ``hubshelf.toml``.
    """
    if path is None:
        chosen = os.environ.get(CONFIG_ENV)
        path = Path(chosen).expanduser() if chosen else find_config()
        if path is None:
            raise ConfigError(
                f"no {CONFIG_NAME} found in {Path.cwd()} or its parents (or set {CONFIG_ENV})"
            )
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"{path}: cannot be read ({type(exc).__name__})") from exc
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: not valid TOML: {exc}") from exc
    return _parse(path, data)


def _table(value: Any, where: str, path: Path) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: {where} must be a table")
    return dict(value)  # pyright: ignore[reportUnknownArgumentType]


def _only(table: Mapping[str, Any], allowed: Collection[str], where: str, path: Path) -> None:
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        options = ", ".join(sorted(allowed))
        raise ConfigError(f"{path}: unknown entry {unknown[0]!r} in {where} (allowed: {options})")


def _strings(value: Any, where: str, path: Path) -> tuple[str, ...]:
    items = cast("list[Any]", value) if isinstance(value, list) else None
    if items is None or not all(isinstance(item, str) for item in items):
        raise ConfigError(f"{path}: {where} must be a list of strings")
    return tuple(cast("list[str]", items))


def _patterns(value: Any, where: str, path: Path) -> tuple[tuple[str, str], ...]:
    table = _table(value, where, path)
    if not all(isinstance(pattern, str) for pattern in table.values()):
        raise ConfigError(f"{path}: {where} must map each field to a regular expression string")
    return tuple((field, str(pattern)) for field, pattern in table.items())


def _parse_keys(raw: Any, path: Path) -> dict[str, Entry]:
    keys: dict[str, Entry] = {}
    for key, value in _table(raw, "[keys]", path).items():
        where = f"[keys] {key!r}"
        if isinstance(value, str):
            keys[key] = Entry(value)
            continue
        table = _table(value, where, path)
        _only(table, ("path", "sidecars", "fields", "marker"), where, path)
        template = table.get("path")
        marker = table.get("marker", True)
        if not isinstance(template, str):
            raise ConfigError(f"{path}: {where} needs a 'path' string")
        if not isinstance(marker, bool):
            raise ConfigError(f"{path}: {where} 'marker' must be true or false")
        keys[key] = Entry(
            template,
            _strings(table.get("sidecars", []), f"{where} 'sidecars'", path),
            _patterns(table.get("fields", {}), f"{where} 'fields'", path),
            marker,
        )
    return keys


def _parse_repos(raw: Any, path: Path) -> dict[str, Repo]:
    repos: dict[str, Repo] = {}
    for label, value in _table(raw, "[repos]", path).items():
        where = f"[repos.{label}]"
        table = _table(value, where, path)
        _only(table, ("repo_id", "type", "strip_prefix", "token_variable", "route"), where, path)
        repo_id = table.get("repo_id")
        repo_type = table.get("type", "model")
        strip_prefix = table.get("strip_prefix", False)
        token_variable = table.get("token_variable")
        route = table.get("route", label)
        if not isinstance(repo_id, str) or "/" not in repo_id:
            raise ConfigError(f"{path}: {where} needs a 'repo_id' like \"user/name\"")
        if repo_type not in REPO_TYPES:
            raise ConfigError(f"{path}: {where} type must be one of {', '.join(REPO_TYPES)}")
        if not isinstance(strip_prefix, bool):
            raise ConfigError(f"{path}: {where} 'strip_prefix' must be true or false")
        if token_variable is not None and not isinstance(token_variable, str):
            raise ConfigError(f"{path}: {where} 'token_variable' must be a string")
        if not isinstance(route, str):
            raise ConfigError(f"{path}: {where} 'route' must be a string")
        if route in repos:
            raise ConfigError(f"{path}: {where} route {route!r} is used twice")
        repos[route] = Repo(repo_id, repo_type, strip_prefix, token_variable)
    return repos


def _parse(path: Path, data: dict[str, Any]) -> Config:
    _only(data, ("root", "keys", "repos", "settings"), "the top level", path)
    root = data.get("root", ".")
    if not isinstance(root, str):
        raise ConfigError(f"{path}: 'root' must be a string")
    repos = _parse_repos(data.get("repos", {}), path)
    if not repos:
        raise ConfigError(f"{path}: needs at least one [repos.<name>] table")
    keys = _parse_keys(data.get("keys", {}), path)
    settings = _table(data.get("settings", {}), "[settings]", path)
    _only(settings, ("allow_public", "max_push_files"), "[settings]", path)
    allow_public = settings.get("allow_public", False)
    max_push_files = settings.get("max_push_files", MAX_PUSH_FILES)
    if not isinstance(allow_public, bool):
        raise ConfigError(f"{path}: [settings] 'allow_public' must be true or false")
    if (
        not isinstance(max_push_files, int)
        or isinstance(max_push_files, bool)
        or max_push_files < 1
    ):
        raise ConfigError(
            f"{path}: [settings] 'max_push_files' must be a whole number of 1 or more"
        )
    config = Config(
        path=path,
        root=(path.parent / Path(root).expanduser()).resolve(),
        keys=keys,
        repos=repos,
        allow_public=allow_public,
        max_push_files=max_push_files,
    )
    try:
        config.registry()
    except ValueError as exc:
        raise ConfigError(f"{path}: [keys] {exc}") from exc
    return config
