"""Registry: artifact keys that resolve to local paths through user-supplied templates.

A key such as ``"model.best"`` maps to a template such as ``"models/{name}/best.safetensors"``.
Placeholders are filled with the fields you pass, and the result is joined to the registry root.
The registry never writes anything by itself; ``resolve`` is the only place the root is joined, and
only ``tracked_files`` / ``untracked_files`` look at the folder on disk.

A key names one main file. An ``Entry`` can add sidecar files that travel with it (weights plus a
JSON config): each sidecar is a suffix that replaces the main file's suffix. Markers
(``<main>.done``) and pointers (``<main>.hfref``) hang off the main file.

A file is "tracked" when its root-relative path matches a key's template, one of its sidecars, or
its ``.done`` marker. Each ``{placeholder}`` is matched by a pattern (by default letters, digits,
dots, underscores and hyphens, not starting with a dot, so ``best (copy).safetensors`` is not
tracked); a key can give its own pattern per field, and ``resolve`` rejects a value its pattern
does not match. A placeholder used twice must match the same text both times. Symlinks, hidden
files and folders, ``.tmp`` files and ``.hfref`` pointers are never listed: the first are not the
artifact itself, the others are local state.

Standard library only.
"""

from __future__ import annotations

import os
import re
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from string import Formatter
from typing import Any

from hubshelf import markers
from hubshelf.atomic import atomic_path
from hubshelf.pointers import POINTER_SUFFIX, pointer_path

ROOT_ENV = "HUBSHELF_ROOT"
LOCAL, POINTER, MISSING = "local", "pointer", "missing"
_FIELD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_FIELD_PATTERN = r"[A-Za-z0-9_-][A-Za-z0-9._-]*"  # never a leading dot: hidden
IGNORED_SUFFIXES = (".tmp", POINTER_SUFFIX)


def _field_pattern(patterns: Mapping[str, str], field: str) -> str:
    """The pattern a field's value must match: the key's own, else ``DEFAULT_FIELD_PATTERN``."""
    return patterns.get(field, DEFAULT_FIELD_PATTERN)


def _regex(template: str, patterns: Mapping[str, str]) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for literal, field, _, _ in Formatter().parse(template):
        parts.append(re.escape(literal))
        if field is None:
            continue
        if field in seen:
            parts.append(f"(?P={field})")
        else:
            seen.add(field)
            parts.append(f"(?P<{field}>{_field_pattern(patterns, field)})")
    return "".join(parts)


def _compile_key(
    template: str,
    sidecars: Sequence[str],
    patterns: Mapping[str, str],
    marker: bool,
) -> tuple[re.Pattern[str], ...]:
    """The patterns a key's files must match in full: the main file, each sidecar and (with
    ``marker``) the ``.done`` marker. Raises ``ValueError`` for a pattern that is not a regular
    expression or names a field the template does not have."""
    fields = {field for _, field, _, _ in Formatter().parse(template) if field is not None}
    for field, pattern in patterns.items():
        if field not in fields:
            raise ValueError(f"pattern for {field!r}, but the template has no such field")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"pattern for {field!r} is not a regular expression: {exc}") from exc
    sources = [_regex(template, patterns)]
    sources += [_regex(str(PurePosixPath(template).with_suffix(s)), patterns) for s in sidecars]
    if marker:
        sources.append(sources[0] + re.escape(markers.MARKER_SUFFIX))
    return tuple(re.compile(source) for source in sources)


def _walk_files(root: Path, ignored: tuple[str, ...] = IGNORED_SUFFIXES) -> list[str]:
    """Root-relative posix paths of the files under ``root``, sorted, without symlinks, hidden
    files or folders, and files ending in one of the ``ignored`` suffixes (by default ``.tmp``
    files and ``.hfref`` pointers)."""
    found: list[str] = []
    for folder, dirs, names in os.walk(root, followlinks=False):
        here = Path(folder)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (here / d).is_symlink())
        for name in sorted(names):
            path = here / name
            if name.startswith(".") or name.endswith(ignored) or path.is_symlink():
                continue
            found.append(path.relative_to(root).as_posix())
    return found


@dataclass(frozen=True)
class Entry:
    """A template plus what belongs to the same artifact.

    ``Entry("models/{name}.safetensors", sidecars=(".json",))`` is the weights file and
    ``models/{name}.json``. ``patterns`` gives a regular expression per placeholder, as
    ``(("seed", "[0-9]+"),)``, for deciding which files are tracked;
    ``resolve`` rejects a value that does not match, so every resolved file is tracked.
    With ``marker`` the ``.done`` marker travels with the file when it is pushed and fetched.
    """

    template: str
    sidecars: tuple[str, ...] = ()
    patterns: tuple[tuple[str, str], ...] = ()
    marker: bool = True


# Keyword parameters of the methods that also take a key's fields as **fields.
_RESERVED_FIELDS = frozenset(
    {
        "key",
        "target",
        "info",
        "enable",
        "latest",
        "update",
        "force",
        "message",
        "cleanup",
        "check_hash",
        "verified",
    }
)


def _fields_of(template: str) -> set[str]:
    names: set[str] = set()
    for _, field, _, _ in Formatter().parse(template):
        if field is None:
            continue
        if not _FIELD.match(field):
            raise ValueError(f"template {template!r}: field {field!r} must be a plain name")
        if field in _RESERVED_FIELDS:
            raise ValueError(
                f"template {template!r}: field {field!r} clashes with a parameter of the methods "
                "that take a key's fields; rename it"
            )
        names.add(field)
    return names


def _check_template(key: str, template: str) -> None:
    posix = PurePosixPath(template.replace("\\", "/"))
    if posix.is_absolute() or re.match(r"^[A-Za-z]:", template) or ".." in posix.parts:
        raise ValueError(f"key {key!r}: template {template!r} must be a relative path without '..'")
    if not template.strip():
        raise ValueError(f"key {key!r}: empty template")
    if any(part.startswith(".") for part in posix.parts):
        raise ValueError(
            f"key {key!r}: template {template!r} names a hidden file or folder (a part starting "
            "with '.'), which status and push never list"
        )
    _fields_of(template)


def _check_fields(key: str, template: str, fields: Mapping[str, Any]) -> None:
    needed = _fields_of(template)
    given = fields.keys()
    if absent := sorted(needed - given):
        raise ValueError(f"key {key!r} needs field(s) {absent}")
    if unexpected := sorted(given - needed):
        raise ValueError(f"key {key!r} has no field(s) {unexpected}")


def _check_value(key: str, name: str, value: Any, pattern: str) -> str:
    """The value as text: a safe path component that matches the field's tracking pattern, so a
    resolved file is always a tracked file."""
    text = str(value)
    if not text or "/" in text or "\\" in text or text in (".", "..") or "\0" in text:
        raise ValueError(f"key {key!r}: field {name}={text!r} is not a safe path component")
    if not re.fullmatch(pattern, text):
        raise ValueError(f"key {key!r}: field {name}={text!r} does not match {pattern}")
    return text


class Registry:
    """Maps artifact keys to files under a root folder.

    ``root`` defaults to ``$HUBSHELF_ROOT`` and then the current folder. ``templates`` maps each key
    to a template string or an ``Entry``.
    """

    def __init__(
        self,
        templates: Mapping[str, str | Entry],
        root: str | os.PathLike[str] | None = None,
    ) -> None:
        self._entries: dict[str, Entry] = {}
        self._tracking: dict[str, tuple[re.Pattern[str], ...]] = {}
        for key, value in templates.items():
            entry = value if isinstance(value, Entry) else Entry(value)
            _check_template(key, entry.template)
            for suffix in entry.sidecars:
                if not suffix.startswith("."):
                    raise ValueError(f"key {key!r}: sidecar {suffix!r} must start with '.'")
            try:
                self._tracking[key] = _compile_key(
                    entry.template, entry.sidecars, dict(entry.patterns), entry.marker
                )
            except ValueError as exc:
                raise ValueError(f"key {key!r}: {exc}") from exc
            self._entries[key] = entry
        chosen = root if root is not None else os.environ.get(ROOT_ENV)
        self.root: Path = Path(chosen).expanduser() if chosen else Path.cwd()

    def keys(self) -> list[str]:
        """All registered keys, sorted."""
        return sorted(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def fields(self, key: str) -> list[str]:
        """Placeholder names a key needs, sorted."""
        return sorted(_fields_of(self._entry(key).template))

    def _entry(self, key: str) -> Entry:
        try:
            return self._entries[key]
        except KeyError:
            raise KeyError(f"unknown artifact key {key!r}") from None

    def _fill(self, key: str, template: str, fields: Mapping[str, Any]) -> Path:
        _check_fields(key, template, fields)
        patterns = dict(self._entry(key).patterns)
        values = {
            field: _check_value(key, field, value, _field_pattern(patterns, field))
            for field, value in fields.items()
        }
        path = self.root / template.format(**values)
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError(f"key {key!r}: {path} is outside the root {self.root}")
        return path

    def resolve(self, key: str, **fields: Any) -> Path:
        """Path of the main file of ``key`` with ``fields`` substituted into its template."""
        entry = self._entry(key)
        return self._fill(key, entry.template, fields)

    def files(self, key: str, **fields: Any) -> list[Path]:
        """The main file followed by its sidecars (just the main file for a plain template)."""
        entry = self._entry(key)
        main = self._fill(key, entry.template, fields)
        return [main, *(main.with_suffix(suffix) for suffix in entry.sidecars)]

    def marker_files(self, key: str, **fields: Any) -> list[Path]:
        """The ``.done`` marker path of the key's main file, when the key lets it travel with the
        file (``Entry.marker``), else an empty list. The marker may not exist yet."""
        entry = self._entry(key)
        if not entry.marker:
            return []
        return [markers.marker_path(self._fill(key, entry.template, fields))]

    def is_tracked(self, relative_path: str) -> bool:
        """True when the root-relative posix path is a key's file, sidecar or marker (see
        the module docstring). The one rule that ``status``, ``push`` and ``cleanup`` share."""
        return any(
            pattern.fullmatch(relative_path)
            for patterns in self._tracking.values()
            for pattern in patterns
        )

    def tracked_files(self) -> list[str]:
        """Root-relative paths of the files on disk that are tracked, sorted."""
        return [p for p in _walk_files(self.root) if self.is_tracked(p)]

    def untracked_files(self) -> list[str]:
        """Root-relative paths of the files on disk that match no key, sorted."""
        return [p for p in _walk_files(self.root) if not self.is_tracked(p)]

    def pointer_artifacts(self) -> list[str]:
        """Root-relative paths of the tracked files that are gone from disk but have a ``.hfref``
        pointer (cleaned up after a push), sorted."""
        found: list[str] = []
        for relative_path in _walk_files(self.root, ignored=(".tmp",)):
            if relative_path.endswith(POINTER_SUFFIX):
                artifact = relative_path.removesuffix(POINTER_SUFFIX)
                if self.is_tracked(artifact) and not (self.root / artifact).is_file():
                    found.append(artifact)
        return found

    def locate(self, target: str | os.PathLike[str], **fields: Any) -> Path:
        """Path for a key (a ``str``), or ``target`` itself when it is a ``Path``.

        A string is always a key and an unknown one raises ``KeyError``, so a typo never becomes a
        stray relative path. Wrap an explicit path in ``Path(...)``.
        """
        if isinstance(target, str):
            return self.resolve(target, **fields)
        return Path(target)

    def relative_path(self, path: Path) -> str:
        """``path`` relative to the root, posix style (the form the Hub backend uses)."""
        absolute = path if path.is_absolute() else self.root / path
        try:
            return absolute.relative_to(self.root).as_posix()
        except ValueError:
            raise ValueError(f"{path} is outside the root {self.root}") from None

    def exists(self, target: str | os.PathLike[str], **fields: Any) -> bool:
        """True when the main file and every sidecar are present locally."""
        if isinstance(target, str):
            return all(p.is_file() for p in self.files(target, **fields))
        return Path(target).is_file()

    def state(self, key: str, **fields: Any) -> str:
        """``"local"`` (all files present), ``"pointer"`` (gone from disk but a ``.hfref`` pointer
        remains) or ``"missing"``."""
        paths = self.files(key, **fields)
        if all(p.is_file() for p in paths):
            return LOCAL
        return POINTER if pointer_path(paths[0]).is_file() else MISSING

    @contextmanager
    def atomic(self, key: str, **fields: Any) -> Generator[Path]:
        """Yield a temp path to write; on a clean exit it replaces the key's main file. The key's
        marker is removed first, so a write that crashes leaves no marker claiming the file is
        complete; call ``mark_complete`` again when the step finishes. Once the new file is in
        place its ``.hfref`` pointer, which described an older version, is removed too."""
        main = self.resolve(key, **fields)
        markers.clear_marker(main)
        with atomic_path(main) as tmp:
            yield tmp
        pointer_path(main).unlink(missing_ok=True)

    def mark_complete(self, key: str, info: Mapping[str, Any] | None = None, **fields: Any) -> Path:
        """Write ``<main>.done`` for the key; ``info`` holds extra marker fields (the key's fields
        are recorded too)."""
        record: dict[str, Any] = {"fields": dict(fields)} if fields else {}
        record.update(info or {})
        return markers.mark_complete(self.resolve(key, **fields), name=key, extra=record)

    def is_complete(self, key: str, *, check_hash: bool = False, **fields: Any) -> bool:
        """True when the key's marker still describes its main file, also after cleanup through
        the pointer (see ``markers.is_complete``)."""
        return markers.is_complete(self.resolve(key, **fields), check_hash=check_hash)

    def read_marker(self, key: str, **fields: Any) -> dict[str, Any] | None:
        """Content of the key's marker, or ``None``."""
        return markers.read_marker(self.resolve(key, **fields))

    def clear_marker(self, key: str, **fields: Any) -> bool:
        """Remove the key's marker; True when there was one."""
        return markers.clear_marker(self.resolve(key, **fields))
