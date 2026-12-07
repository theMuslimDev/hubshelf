"""Hugging Face Hub backend: fetch, push, verify, clean up and compare artifacts with a Hub repo.

The Hub is the store of truth; the local folder is a cache. ``HubStore`` maps the registry's
root-relative paths to repos (see ``Repo``). Scripts use the key-based methods (``fetch``,
``push``, ``verify``, ``cleanup``, ``status``); the command line uses the path-based ones
(``fetch_tracked``, ``status_report``, ``push_tracked``, ``verify_tracked``, ``cleanup_tracked``).

Nothing touches the network unless asked. ``fetch`` needs ``enable=True`` per call or
``enable_fetch=True`` on the store; ``push``, ``verify``, ``status`` and ``probe`` are explicit
calls. No Hub call happens when a store is created, and ``huggingface_hub``
is imported only when a call needs it.

None of them raises on a network, auth or Hub error: they log a warning and return ``ok=False`` (or
``unknown`` states) with the reason in the result. Wrong keys or fields still raise ``KeyError`` /
``ValueError``, because those are bugs in your code. Every download is checked against the Hub's
size and sha256 before it is moved into place, so a corrupted download leaves no file.

``cleanup`` removes local files only after the same ``push`` / ``verify`` result found them equal on
the Hub (size and sha256), and never the ``.done`` marker. Each removed file leaves
``<file>.hfref`` (see ``hubshelf.pointers``). ``push`` refuses repos that are not private unless
the store was created with ``allow_public=True``.

Tests and callers can pass a stand-in ``api`` (the parts of ``HfApi`` used: ``repo_info``,
``get_paths_info``, ``create_commit``) and ``download`` (``(repo_id, repo_type, path_in_repo,
revision, local_dir) -> Path``).
"""

from __future__ import annotations

import functools
import logging
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Concatenate, Literal

from hubshelf import env, interrupt
from hubshelf.hashing import BATCH_FILES, Sha256Cache, sha256, split_batches
from hubshelf.markers import MARKER_SUFFIX, read_marker
from hubshelf.pointers import (
    POINTER_SUFFIX,
    Pointer,
    pointer_path,
    read_pointer,
    write_pointer,
)
from hubshelf.registry import Registry
from hubshelf.results import (
    DIVERGED,
    IN_SYNC,
    LOCAL_NEWER,
    MISSING,
    REMOTE_CHANGED,
    REMOTE_DELETED,
    UNKNOWN,
    FetchResult,
    FileStatus,
    PointerPruneResult,
    PushResult,
    RemoteFile,
    RepoProbe,
    StatusReport,
)
from hubshelf.state import Base, load_bases, record_bases
from hubshelf.sync import ADVICE, conflict_note, status_row, sync_state

logger = logging.getLogger(__name__)

TOKEN_SHAPE = re.compile(r"hf_[A-Za-z0-9]{8,}")
MAX_PUSH_FILES = 100
PUSH_ATTEMPTS = 3  # tries per commit batch
RETRY_WAIT = 2.0  # seconds; attempt n waits n times this

Download = Callable[[str, str, str, str | None, Path], Path]
RepoType = Literal["model", "dataset", "space"]


class PushIncompleteError(Exception):
    """A commit batch kept failing; the message says how many files reached the Hub."""


@dataclass(frozen=True)
class Repo:
    """A Hub repo and how paths map into it.

    ``repo_type`` is ``"model"``, ``"dataset"`` or ``"space"``. With ``strip_prefix`` the route
    prefix is removed from the path in the repo (``models/a/b.safetensors`` becomes
    ``a/b.safetensors``). ``token_variable`` overrides the ``HF_TOKEN_<NAME>`` name derived from the
    repo id.
    """

    repo_id: str
    repo_type: RepoType = "model"
    strip_prefix: bool = False
    token_variable: str | None = None


def _is_under(prefix: str, relative_path: str) -> bool:
    """True when ``relative_path`` is the route ``prefix`` itself or sits inside that folder. The
    empty prefix matches everything."""
    if prefix == "":
        return True
    return relative_path == prefix or relative_path.startswith(prefix.rstrip("/") + "/")


def _remote_file_from(entry: Any) -> RemoteFile:
    """The size and hashes of one ``get_paths_info`` entry: the sha256 only for LFS files, the git
    blob id for the rest."""
    lfs = getattr(entry, "lfs", None)
    sha256 = lfs.sha256 if lfs is not None else None
    return RemoteFile(entry.size, sha256, getattr(entry, "blob_id", None))


def _http_status(exc: Exception) -> int | None:
    """The HTTP status of a ``huggingface_hub`` error (``exc.response.status_code``), or ``None``
    for an error without a response."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def _is_auth_failure(exc: Exception) -> bool:
    """True for an HTTP 401 / 403, or the errors the Hub raises for a private or gated repo it will
    not show to this caller."""
    return _http_status(exc) in (401, 403) or type(exc).__name__ in (
        "RepositoryNotFoundError",
        "GatedRepoError",
    )


# Network errors without an HTTP status, by class name so no HTTP library is imported: httpx's
# TransportError (connect, read, write, protocol, timeouts), the built-in ConnectionError and
# TimeoutError with their subclasses, and requests' ConnectionError and Timeout.
_NETWORK_ERRORS = frozenset({"TransportError", "ConnectionError", "TimeoutError", "Timeout"})


def _is_transient(exc: Exception) -> bool:
    """Worth retrying: HTTP 429 or 5xx, or a network error without a response (see
    ``_NETWORK_ERRORS``). Other HTTP errors (a bad token, a missing repo), local file errors and
    anything else fail at once."""
    status = _http_status(exc)
    if status is not None:
        return status == 429 or status >= 500
    return any(cls.__name__ in _NETWORK_ERRORS for cls in type(exc).__mro__)


def _pointer_mismatch(relative_path: str, pointer: Pointer) -> str:
    return (
        f"{relative_path}: the Hub copy is not the version its pointer records "
        f"(sha256 {pointer.sha256[:12]}); nothing was replaced. Fetch with latest=True "
        "(hubshelf fetch --latest) to take the Hub's current version instead."
    )


@dataclass(frozen=True)
class _PushPlan:
    """One repo's part of a push: what to upload, the commit it was compared with, the uploads
    that would overwrite newer Hub data (``conflicts``), and the files left out because only the
    Hub changed them (``skipped``: root-relative path -> why)."""

    hub: Any
    repo: Repo
    members: dict[str, str]
    todo: dict[str, Path]
    head: str | None
    conflicts: list[str]
    skipped: dict[str, str]


def _sharing_hashes[**P, R](
    method: Callable[Concatenate[Any, P], R],
) -> Callable[Concatenate[Any, P], R]:
    """Give one public call, and the calls it makes, a shared ``Sha256Cache``: status, push and
    verify then read each file once. The cache is dropped when the outermost call returns."""

    @functools.wraps(method)
    def wrapper(store: Any, /, *args: P.args, **kwargs: P.kwargs) -> R:
        if store._hashes is not None:
            return method(store, *args, **kwargs)
        store._hashes = Sha256Cache()
        try:
            return method(store, *args, **kwargs)
        finally:
            store._hashes = None

    return wrapper


class HubStore:
    """Fetch, push, verify, clean up and compare the files of a ``Registry`` with Hub repos.

    ``repos`` is one ``Repo`` (every file goes there under its root-relative path) or a mapping from
    a root-relative route prefix such as ``"models"`` to a ``Repo``; the longest matching prefix
    wins and a path with no route raises ``ValueError``. ``env_file`` is the ``.env`` the tokens are
    read from.
    """

    def __init__(
        self,
        registry: Registry,
        repos: Repo | Mapping[str, Repo],
        *,
        enable_fetch: bool = False,
        allow_public: bool = False,
        api: Any = None,
        download: Download | None = None,
        env_file: Path | None = None,
        max_push_files: int = MAX_PUSH_FILES,
        push_attempts: int = PUSH_ATTEMPTS,
        retry_wait: float = RETRY_WAIT,
    ) -> None:
        self.registry = registry
        self.routes: dict[str, Repo] = {"": repos} if isinstance(repos, Repo) else dict(repos)
        self.enable_fetch = enable_fetch
        self.allow_public = allow_public
        self.max_push_files = max_push_files
        self.push_attempts = max(1, push_attempts)
        self.retry_wait = retry_wait
        self._api = api
        self._download = download
        self._env_file = env_file
        self._hashes: Sha256Cache | None = None  # set for the length of one public call
        self._without_token: dict[str, str | None] = {}  # repo id -> its token_variable
        self._tokens: set[str] = set()  # token values handed out, to keep them out of messages

    @classmethod
    def from_config(
        cls,
        path: Path | None = None,
        *,
        enable_fetch: bool = False,
        api: Any = None,
        download: Download | None = None,
        env_file: Path | None = None,
        push_attempts: int = PUSH_ATTEMPTS,
        retry_wait: float = RETRY_WAIT,
    ) -> HubStore:
        """Build the store from ``hubshelf.toml`` (see ``hubshelf.config``): the keys, the root, the
        repos and the settings come from the file. ``path`` defaults to ``$HUBSHELF_CONFIG`` or the
        nearest ``hubshelf.toml``. ``env_file`` defaults to ``$HUBSHELF_ENV``, else the ``.env``
        next to that file, wherever the command runs from. The other arguments are as in the
        constructor."""
        from hubshelf.config import load_config

        config = load_config(path)
        env_file = env_file or env.default_path(config.path.resolve().parent)
        return cls(
            config.registry(),
            config.repos,
            enable_fetch=enable_fetch,
            allow_public=config.allow_public,
            api=api,
            download=download,
            env_file=env_file,
            max_push_files=config.max_push_files,
            push_attempts=push_attempts,
            retry_wait=retry_wait,
        )

    def route(self, relative_path: str) -> tuple[Repo, str]:
        """``(repo, path in repo)`` of a root-relative posix path."""
        matching = [prefix for prefix in self.routes if _is_under(prefix, relative_path)]
        best = max(matching, key=len, default=None)
        if best is None:
            raise ValueError(f"{relative_path}: no Hub repo is configured for this path")
        repo = self.routes[best]
        if repo.strip_prefix and best:
            rest = relative_path[len(best.rstrip("/")) :].lstrip("/")
            if not rest:
                raise ValueError(
                    f"{relative_path}: nothing left after stripping the prefix {best!r}"
                )
            return repo, rest
        return repo, relative_path

    def _group(self, relative_paths: Iterable[str]) -> dict[Repo, dict[str, str]]:
        """Repo -> {root-relative path: path in repo}."""
        out: dict[Repo, dict[str, str]] = {}
        for relative_path in relative_paths:
            repo, path_in_repo = self.route(relative_path)
            out.setdefault(repo, {})[relative_path] = path_in_repo
        return out

    def _token(self, repo: Repo) -> str | None:
        """The repo's token, or ``None``. Remembers which repos had none, to explain an auth error
        later, and the token values, to keep them out of error messages."""
        token = env.token_for(repo.repo_id, self._env_file, variable=repo.token_variable)
        if token is None:
            self._without_token[repo.repo_id] = repo.token_variable
        else:
            self._without_token.pop(repo.repo_id, None)
            self._tokens.add(token)
        return token

    def _redact(self, text: str) -> str:
        """``text`` without any token value this store has used, and without anything shaped like a
        Hugging Face token."""
        for token in sorted(self._tokens, key=len, reverse=True):
            text = text.replace(token, "***")
        return TOKEN_SHAPE.sub("hf_***", text)

    def _error_text(self, exc: Exception) -> str:
        """``ExceptionName: message``; for an auth failure while a repo had no token, also says
        which variables were looked for and that ``huggingface_hub`` then used its own login. Token
        values are replaced by ``***``."""
        text = f"{type(exc).__name__}: {exc}"
        if self._without_token and _is_auth_failure(exc):
            looked_for = " ".join(
                env.missing_message(repo_id, self._env_file, variable) + "."
                for repo_id, variable in self._without_token.items()
            )
            text += (
                f". {looked_for} hubshelf then passed no token, so huggingface_hub used its own"
                " stored login (hf auth login), if there is one."
                " Run `hubshelf doctor` to check your setup."
            )
        return self._redact(text)

    def _sha256(self, path: Path) -> str:
        """sha256 of a local file, read once per public call (see ``_sharing_hashes``)."""
        return self._hashes(path) if self._hashes is not None else sha256(path)

    def _hub(self, repo: Repo) -> Any:
        if self._api is not None:
            return self._api
        from huggingface_hub import HfApi

        return HfApi(token=self._token(repo))

    def _fetch_file(
        self, repo: Repo, path_in_repo: str, revision: str | None, local_dir: Path
    ) -> Path:
        if self._download is not None:
            return self._download(repo.repo_id, repo.repo_type, path_in_repo, revision, local_dir)
        from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]

        token = self._token(repo)
        return Path(
            hf_hub_download(
                repo.repo_id,
                path_in_repo,
                repo_type=repo.repo_type,
                revision=revision,
                local_dir=str(local_dir),
                token=token,
            )
        )

    @staticmethod
    def _revision(hub: Any, repo: Repo) -> str | None:
        sha = getattr(hub.repo_info(repo.repo_id, repo_type=repo.repo_type), "sha", None)
        return str(sha) if sha else None

    @staticmethod
    def _remote_files(
        hub: Any, repo: Repo, paths_in_repo: Sequence[str], revision: str | None
    ) -> dict[str, RemoteFile]:
        """Path in repo -> metadata, for the paths that exist (``get_paths_info`` with
        ``expand=True``), asked for in batches."""
        found: dict[str, RemoteFile] = {}
        for start in range(0, len(paths_in_repo), BATCH_FILES):
            batch = list(paths_in_repo[start : start + BATCH_FILES])
            entries = hub.get_paths_info(
                repo.repo_id, batch, repo_type=repo.repo_type, revision=revision, expand=True
            )
            for entry in entries:
                if hasattr(entry, "size"):  # folders have no size
                    found[entry.path] = _remote_file_from(entry)
        return found

    def _key_paths(self, key: str, **fields: Any) -> list[Path]:
        """The key's files and, when the key lets it travel and it exists, its ``.done`` marker."""
        markers = [m for m in self.registry.marker_files(key, **fields) if m.is_file()]
        return [*self.registry.files(key, **fields), *markers]

    def _relative_paths(self, paths: Iterable[Path]) -> list[str]:
        return [self.registry.relative_path(p) for p in paths]

    def fetch(
        self,
        key: str,
        *,
        enable: bool | None = None,
        latest: bool = False,
        update: bool = False,
        **fields: Any,
    ) -> FetchResult:
        """Make the files of ``key`` available locally; the result's ``.path`` is the key's main
        file.

        Files already present are left alone and nothing is contacted. Missing ones are downloaded
        (only when fetching is enabled), verified against the Hub's size and sha256 and renamed
        into place. A file that has a ``.hfref`` pointer comes back as the version the pointer
        records (its revision, checked against its sha256), so cleaning up and fetching again
        never swaps in a newer file pushed meanwhile; ``latest=True`` takes the Hub's current
        commit instead. ``update=True`` also replaces present files that changed on the Hub but
        not here (``remote_changed``), its marker included; a file changed in both places
        (``diverged``) is never replaced and makes the result not ok. Each file that arrives
        becomes this machine's base version (see ``hubshelf.state``). Never raises on network
        errors.
        """
        paths = self._key_paths(key, **fields) if update else self.registry.files(key, **fields)
        result = self.fetch_paths(paths, enable=enable, latest=latest, update=update)
        if result.ok and result.downloaded:
            self._fetch_markers(self.registry.marker_files(key, **fields), result)
        return result

    def _fetch_markers(self, marker_paths: Sequence[Path], result: FetchResult) -> None:
        """Bring the key's ``.done`` marker too when the Hub has one, so a fetched artifact arrives
        complete. A key with no marker on the Hub is fine; a failure here only logs a warning."""
        bases: dict[str, Base] = {}
        try:
            for repo, members in self._group(self._missing_locally(marker_paths)).items():
                hub = self._hub(repo)
                for relative_path, path_in_repo in members.items():
                    # the marker of the version that came back, not of the latest one
                    main = relative_path.removesuffix(MARKER_SUFFIX)
                    revision = result.revisions.get(main)
                    remote = self._remote_files(hub, repo, [path_in_repo], revision)
                    if path_in_repo in remote:
                        self._fetch_and_record(
                            repo, relative_path, path_in_repo, revision, remote, result, bases
                        )
                        self._drop_marker_of_another_version(relative_path, main, result, bases)
        except Exception as exc:
            logger.warning(f"marker not fetched: {self._error_text(exc)}")
        finally:
            record_bases(self.registry.root, bases)

    def _drop_marker_of_another_version(
        self, marker: str, main: str, result: FetchResult, bases: dict[str, Base]
    ) -> None:
        """Remove a just-fetched marker whose sha256 is not the main file's: it was written for an
        earlier version (a rerun pushed new output without marking it complete), so it must not
        make this one complete. A marker without a sha256 (written by an older version) stays."""
        record = read_marker(self.registry.root / main) or {}
        recorded = record.get("sha256")
        local = self.registry.root / main
        known = result.sha256.get(main) or (self._sha256(local) if local.is_file() else None)
        if recorded is None or known is None or recorded == known:
            return
        (self.registry.root / marker).unlink(missing_ok=True)
        result.downloaded.remove(marker)
        result.sha256.pop(marker, None)
        result.revisions.pop(marker, None)
        bases.pop(marker, None)
        logger.warning(
            f"{marker}: the marker on the Hub does not describe this version of {main} (it was "
            "written for an earlier one); left out, so the file is not complete"
        )

    @_sharing_hashes
    def fetch_paths(
        self,
        paths: Sequence[Path],
        *,
        enable: bool | None = None,
        latest: bool = False,
        update: bool = False,
    ) -> FetchResult:
        """Like ``fetch`` for explicit paths under the registry root.

        A file that is missing (or, with ``update``, any file) under a folder no repo serves is
        skipped and named in ``error``, and the result is not ok; the other files are still
        fetched. A failure partway keeps what had already arrived in ``downloaded``."""
        first = paths[0] if paths else None
        bases: dict[str, Base] = {}
        result = FetchResult(first, False)
        problems: list[str] = []
        try:
            missing = self._missing_locally(paths)
            wanted = self._relative_paths(paths) if update else missing
            if unrouted := [r for r in wanted if not self._is_routed(r)]:
                problems.append(f"no Hub repo is configured for: {', '.join(unrouted)}")
                paths = [p for p in paths if self.registry.relative_path(p) not in unrouted]
                missing = [r for r in missing if r not in unrouted]
            if not missing and not update and not problems:
                result.ok = True
                return result
            if not (enable if enable is not None else self.enable_fetch):
                result.error = "fetch is off (pass enable=True, or enable_fetch=True on the store)"
                return result
            stale, diverged = self._changed_on_the_hub(paths, missing) if update else ([], [])
            for repo, members in self._group([*missing, *stale]).items():
                self._download_group(repo, members, result, latest, bases)
            if diverged:
                problems.append(
                    "not updated, changed here and on the Hub (push --force to keep yours, or "
                    f"move yours aside and fetch again): {', '.join(diverged)}"
                )
            result.ok = not problems
            result.error = "; ".join(problems) or None
            if result.downloaded:
                logger.info(f"fetched from the Hub: {', '.join(result.downloaded)}")
            return result
        except Exception as exc:
            # network, auth, missing file, bad download: what already arrived stays listed
            error = self._error_text(exc)
            logger.warning(f"fetch failed: {error}")
            result.ok = False
            result.error = "; ".join([*problems, error])
            return result
        finally:
            record_bases(self.registry.root, bases)

    def _changed_on_the_hub(
        self, paths: Sequence[Path], missing: Sequence[str]
    ) -> tuple[list[str], list[str]]:
        """Among the present ``paths``: those changed on the Hub only (``remote_changed``) and
        those changed in both places (``diverged``). Raises when any could not be compared."""
        present = [p for p in paths if self.registry.relative_path(p) not in missing]
        rows = self._status_paths(present)
        if unknown := [f"{r.relative_path} ({r.note})" for r in rows if r.state == UNKNOWN]:
            raise ConnectionError(f"could not compare with the Hub: {', '.join(unknown)}")
        stale = [r.relative_path for r in rows if r.state == REMOTE_CHANGED]
        return stale, [r.relative_path for r in rows if r.state == DIVERGED]

    def _missing_locally(self, paths: Sequence[Path]) -> list[str]:
        """The root-relative paths among ``paths`` that are not files on disk."""
        relative_paths = self._relative_paths(paths)
        return [r for r in relative_paths if not (self.registry.root / r).is_file()]

    def _download_group(
        self,
        repo: Repo,
        members: Mapping[str, str],
        result: FetchResult,
        latest: bool,
        bases: dict[str, Base],
    ) -> None:
        """Download one repo's files into place (``members``: root-relative path -> path in repo),
        recording each on ``result`` and its new base in ``bases``. A file with a pointer is
        downloaded at the pointer's revision and must have its sha256, unless ``latest``."""
        hub = self._hub(repo)
        head = self._revision(hub, repo)
        pointers = {} if latest else self._pointers(members)
        floating = [r for r in members if r not in pointers]
        remote = self._remote_files(hub, repo, [members[r] for r in floating], head)
        for relative_path in floating:
            self._fetch_and_record(
                repo, relative_path, members[relative_path], head, remote, result, bases
            )
        for relative_path, pointer in pointers.items():
            path_in_repo = members[relative_path]
            revision = pointer.revision or head
            pinned = self._remote_files(hub, repo, [path_in_repo], revision)
            self._fetch_and_record(
                repo, relative_path, path_in_repo, revision, pinned, result, bases, pointer
            )

    def _fetch_and_record(
        self,
        repo: Repo,
        relative_path: str,
        path_in_repo: str,
        revision: str | None,
        remote: Mapping[str, RemoteFile],
        result: FetchResult,
        bases: dict[str, Base],
        pointer: Pointer | None = None,
    ) -> None:
        """Fetch one file (see ``_fetch_one``) and record it on ``result`` and in ``bases``."""
        remote_file = remote.get(path_in_repo)
        digest = self._fetch_one(repo, relative_path, path_in_repo, revision, remote_file, pointer)
        result.sha256[relative_path] = digest
        result.revisions[relative_path] = revision
        result.downloaded.append(relative_path)
        if remote_file is not None:
            bases[relative_path] = Base(digest, remote_file.size, remote_file.blob_id, revision)

    def _pointers(self, members: Mapping[str, str]) -> dict[str, Pointer]:
        """Root-relative path -> its ``.hfref`` pointer, for the members that are missing here and
        have a readable one. A pointer next to a file that is present is out of date (the step ran
        again, or a ``git pull`` brought it in) and never pins anything."""
        found: dict[str, Pointer] = {}
        for relative_path in members:
            if (self.registry.root / relative_path).is_file():
                continue
            pointer = read_pointer(self.registry.root / relative_path)
            if pointer is not None:
                found[relative_path] = pointer
        return found

    def _fetch_one(
        self,
        repo: Repo,
        relative_path: str,
        path_in_repo: str,
        revision: str | None,
        remote: RemoteFile | None,
        pointer: Pointer | None = None,
    ) -> str:
        """Download one file next to its destination, verify it (against ``pointer``'s sha256 too,
        when given), move it into place; returns its sha256."""
        if remote is None:
            raise FileNotFoundError(f"{relative_path} is not in {repo.repo_id} at {revision}")
        if pointer is not None and remote.sha256 not in (None, pointer.sha256):
            raise ValueError(_pointer_mismatch(relative_path, pointer))
        dest = self.registry.root / relative_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".hubshelf-"))
        with interrupt.cleanup_scope(lambda: shutil.rmtree(tmp, ignore_errors=True)):
            got = self._fetch_file(repo, path_in_repo, revision, tmp)
            if not remote.matches(got):
                raise ValueError(
                    f"{relative_path}: downloaded file does not match the Hub's size/sha256; "
                    "discarded"
                )
            digest = sha256(got)
            if pointer is not None and digest != pointer.sha256:
                raise ValueError(_pointer_mismatch(relative_path, pointer))
            got.replace(dest)
        pointer_path(dest).unlink(missing_ok=True)
        return digest

    def verify(self, key: str, **fields: Any) -> PushResult:
        """Compare the key's local files with the Hub (size and sha256); ``verified`` holds those
        found equal."""
        return self._verify_paths(self._key_paths(key, **fields))

    @_sharing_hashes
    def _verify_paths(self, paths: Sequence[Path]) -> PushResult:
        """Like ``verify`` for explicit paths. Never raises on network errors."""
        result = PushResult(ok=False)
        relative_paths = self._relative_paths(paths)
        bases: dict[str, Base] = {}
        try:
            for repo, members in self._group(relative_paths).items():
                self._verify_group(repo, members, result, bases)
        except Exception as exc:
            result.errors.append(self._error_text(exc))
        finally:
            record_bases(self.registry.root, bases)
        result.ok = not result.errors and len(result.verified) == len(relative_paths)
        if not result.ok:
            logger.warning(f"verify failed for {len(result.errors)} file(s): {result.errors[:3]}")
        return result

    def _verify_group(
        self,
        repo: Repo,
        members: Mapping[str, str],
        result: PushResult,
        bases: dict[str, Base],
    ) -> None:
        """Compare one repo's files with the Hub (``members``: root-relative path -> path in repo),
        recording the outcome of each on ``result`` and each verified file's base in ``bases``."""
        hub = self._hub(repo)
        revision = self._revision(hub, repo)
        remote = self._remote_files(hub, repo, list(members.values()), revision)
        for relative_path, path_in_repo in members.items():
            self._verify_one(relative_path, remote.get(path_in_repo), revision, result, bases)

    def _verify_one(
        self,
        relative_path: str,
        remote_file: RemoteFile | None,
        revision: str | None,
        result: PushResult,
        bases: dict[str, Base],
    ) -> None:
        """The three outcomes for one file: not on disk, not on the Hub, or compared by size and
        sha256 (a verified file becomes this machine's base version)."""
        local = self.registry.root / relative_path
        if not local.is_file():
            result.errors.append(f"{relative_path}: not on disk")
        elif remote_file is None:
            result.errors.append(f"{relative_path}: not on the Hub")
        else:
            digest = self._sha256(local)
            if remote_file.matches(local, lambda: digest):
                result.verified[relative_path] = digest
                result.revisions[relative_path] = revision
                bases[relative_path] = Base(digest, remote_file.size, remote_file.blob_id, revision)
            else:
                result.errors.append(f"{relative_path}: size or sha256 differs from the Hub")

    def push(
        self,
        key: str,
        *,
        message: str | None = None,
        cleanup: bool = False,
        force: bool = False,
        **fields: Any,
    ) -> PushResult:
        """Upload the key's files that differ from the Hub, then verify them by sha256.

        A file whose Hub copy changed since this machine last fetched or pushed it
        (``remote_changed`` or ``diverged``, see ``status``) is not overwritten: nothing is pushed
        and the result says why, unless ``force=True``. With ``cleanup=True`` the verified local
        files are removed afterwards (see ``cleanup``).
        """
        return self._push_paths(
            self._key_paths(key, **fields), message=message, cleanup=cleanup, force=force
        )

    @_sharing_hashes
    def _push_paths(
        self,
        paths: Sequence[Path],
        *,
        message: str | None = None,
        cleanup: bool = False,
        force: bool = False,
    ) -> PushResult:
        """Like ``push`` for explicit paths.

        Uploads only new or different files, in batched commits based on the commit it compared
        with (``parent_commit``, so the Hub refuses a push that raced another one); refuses
        (``ok=False``, nothing uploaded) when a repo is not private (unless ``allow_public``), more
        than ``max_push_files`` files would be uploaded, or a Hub copy changed since this
        machine's base (unless ``force``). ``force`` keeps this machine's version of files changed
        here and on the Hub (``diverged``) or deleted on the Hub (``remote_deleted``); a file
        changed only on the Hub (``remote_changed``) is never uploaded, forced or not, and makes
        the result not ok. Never raises on network errors.
        """
        pushed: list[str] = []
        relative_paths = self._relative_paths(paths)
        try:
            bases = load_bases(self.registry.root)
            plans = [
                self._plan_push(repo, members, bases)
                for repo, members in self._group(relative_paths).items()
            ]
            conflicts = [line for plan in plans for line in plan.conflicts]
            if conflicts and not force:
                logger.warning(f"push refused: {len(conflicts)} file(s) changed on the Hub")
                return PushResult(ok=False, errors=conflicts)
            for plan in plans:
                self._push_plan(plan, message, pushed)
        except Exception as exc:
            error = self._error_text(exc)
            logger.warning(f"push failed: {error}")
            return PushResult(ok=False, pushed=pushed, errors=[error])
        skipped = {path: why for plan in plans for path, why in plan.skipped.items()}
        result = self._verify_paths(
            [p for p in paths if self.registry.relative_path(p) not in skipped]
        )
        result.pushed = pushed
        if skipped:
            result.errors += list(skipped.values())
            result.ok = False
        if result.ok:
            logger.info(f"pushed: {len(pushed)} new or changed, {len(result.verified)} verified")
            if cleanup:
                result.cleaned = self._cleanup_paths(paths, result)
        return result

    def _plan_push(
        self, repo: Repo, members: Mapping[str, str], bases: Mapping[str, Base]
    ) -> _PushPlan:
        """What pushing one repo's files would upload (``members``: root-relative path -> path in
        repo), compared with the repo's current commit, and which uploads would overwrite a Hub
        copy that changed since this machine's base. Raises for a repo that is not private (unless
        ``allow_public``) and for more than ``max_push_files`` files."""
        hub = self._hub(repo)
        info = hub.repo_info(repo.repo_id, repo_type=repo.repo_type)
        if not self.allow_public and getattr(info, "private", None) is not True:
            raise PermissionError(f"{repo.repo_id} is not private; refusing to upload")
        head = getattr(info, "sha", None)
        remote = self._remote_files(hub, repo, list(members.values()), head)
        todo = self._files_to_upload(members, remote)
        conflicts: list[str] = []
        skipped: dict[str, str] = {}
        for relative_path, path_in_repo in members.items():
            if path_in_repo not in todo:
                continue
            remote_file = remote.get(path_in_repo)
            base = bases.get(relative_path)
            if remote_file is None:
                if base is None:  # new here
                    continue
                state = REMOTE_DELETED
            else:
                local = self.registry.root / relative_path
                state = sync_state(local, remote_file, base, self._sha256)
                if state == LOCAL_NEWER:
                    continue
            line = f"{relative_path}: {conflict_note(state, base)}; {ADVICE[state]}"
            conflicts.append(line)
            if state == REMOTE_CHANGED:  # nothing of ours to keep: never upload it
                del todo[path_in_repo]
                skipped[relative_path] = line
        if len(todo) > self.max_push_files:
            raise ValueError(
                f"{len(todo)} files to upload to {repo.repo_id} exceed "
                f"max_push_files={self.max_push_files}"
            )
        return _PushPlan(hub, repo, dict(members), todo, head, conflicts, skipped)

    def _push_plan(self, plan: _PushPlan, message: str | None, pushed: list[str]) -> None:
        """Upload one repo's planned files. The root-relative paths that reached the Hub are added
        to ``pushed``, also when a later batch fails."""
        committed: list[str] = []
        try:
            if plan.todo:
                self._commit(plan.hub, plan.repo, plan.todo, message, committed, plan.head)
        finally:
            pushed += [path for path in plan.members if plan.members[path] in committed]

    def _files_to_upload(
        self, members: Mapping[str, str], remote: Mapping[str, RemoteFile]
    ) -> dict[str, Path]:
        """Path in repo -> local file, for the local files that are not on the Hub or differ from
        it."""
        todo: dict[str, Path] = {}
        for relative_path, path_in_repo in members.items():
            local = self.registry.root / relative_path
            if not local.is_file():
                continue
            remote_file = remote.get(path_in_repo)
            if remote_file is None or not remote_file.matches(
                local, lambda local=local: self._sha256(local)
            ):
                todo[path_in_repo] = local
        return todo

    def _commit(
        self,
        hub: Any,
        repo: Repo,
        files: Mapping[str, Path],
        message: str | None,
        committed: list[str],
        parent: str | None = None,
    ) -> str | None:
        """Upload ``files`` (repo path -> local file) in batched commits, retrying a failed batch;
        returns the last commit's sha. Each commit names the one before it (``parent``, then the
        previous batch) as ``parent_commit``, so the Hub refuses it if someone pushed meanwhile.

        ``committed`` gets the repo paths of each batch once it is on the Hub, so the caller still
        knows what landed if a later batch fails for good (``PushIncompleteError``).
        """
        from huggingface_hub import CommitOperationAdd

        parts = split_batches([(name, files[name].stat().st_size) for name in files])
        sha: str | None = parent
        for i, part in enumerate(parts, 1):
            ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(files[r])) for r in part]
            text = message or f"add {len(part)} files ({i}/{len(parts)})"
            try:
                info = self._retry(
                    f"commit {i}/{len(parts)}",
                    lambda ops=ops, text=text, sha=sha: hub.create_commit(
                        repo.repo_id,
                        ops,
                        repo_type=repo.repo_type,
                        commit_message=text,
                        parent_commit=sha,
                    ),
                )
            except Exception as exc:
                left = len(files) - len(committed)
                raise PushIncompleteError(
                    f"{repo.repo_id}: commit {i} of {len(parts)} failed after {self.push_attempts} "
                    f"attempt(s) ({type(exc).__name__}: {exc}). {len(committed)} of {len(files)} "
                    f"files were uploaded, {left} were not. Run push again to send the rest."
                ) from exc
            committed += part
            sha = getattr(info, "oid", None) or sha
        return sha

    def _retry(self, label: str, call: Callable[[], Any]) -> Any:
        """Call ``call`` up to ``push_attempts`` times, waiting a little longer after each transient
        failure (see ``_is_transient``); any other failure, and the last one, propagates."""
        for attempt in range(1, self.push_attempts):
            try:
                return call()
            except Exception as exc:
                if not _is_transient(exc):
                    raise
                logger.warning(
                    f"{label} failed ({type(exc).__name__}); retrying "
                    f"({attempt}/{self.push_attempts - 1})"
                )
                time.sleep(self.retry_wait * attempt)
        return call()

    def cleanup(self, key: str, verified: PushResult, **fields: Any) -> list[str]:
        """Delete the key's local files that ``verified`` (from a ``push`` / ``verify`` call) found
        equal on the Hub."""
        return self._cleanup_paths(self.registry.files(key, **fields), verified)

    def _cleanup_paths(self, paths: Sequence[Path], verified: PushResult) -> list[str]:
        """Delete local files that ``verified`` found equal on the Hub; returns the root-relative
        paths deleted.

        Nothing is deleted when ``verified.ok`` is false, for a path the result did not verify, or
        when the file changed since the verification.
        ``.done`` markers and ``.hfref`` pointers are never removed; each deleted file gets its
        pointer first.
        """
        if not verified.ok:
            logger.warning("cleanup skipped: the push/verify result is not ok")
            return []
        deleted: list[str] = []
        for relative_path in self._relative_paths(paths):
            local = self.registry.root / relative_path
            digest = verified.verified.get(relative_path)
            if (
                relative_path.endswith((MARKER_SUFFIX, POINTER_SUFFIX))
                or digest is None
                or not local.is_file()
            ):
                continue
            if sha256(local) != digest:
                logger.warning(
                    f"cleanup skipped for {relative_path}: changed since it was verified"
                )
                continue
            write_pointer(
                local,
                Pointer(
                    relative_path,
                    digest,
                    local.stat().st_size,
                    verified.revisions.get(relative_path),
                ),
            )
            local.unlink()
            deleted.append(relative_path)
        if deleted:
            logger.info(
                f"removed {len(deleted)} local file(s) now held on the Hub "
                f"(pointers: *{POINTER_SUFFIX})"
            )
        return deleted

    def _stale_among(self, artifacts: Sequence[str]) -> list[str]:
        """The ``artifacts`` (root-relative paths with a ``.hfref`` pointer) whose file is gone from
        the Hub: missing from the commit the pointer records and from the current commit. A
        pinned commit that no longer exists (the Hub answers it with no entries, for example after
        its history was squashed) is not enough while the current commit still has the file.
        Raises on a Hub error or a path with no route."""
        stale: list[str] = []
        for repo, members in self._group(artifacts).items():
            hub = self._hub(repo)
            by_revision: dict[str | None, list[str]] = {}
            for relative_path in members:
                pointer = read_pointer(self.registry.root / relative_path)
                revision = pointer.revision if pointer is not None else None
                by_revision.setdefault(revision, []).append(relative_path)
            for revision, relative_paths in by_revision.items():
                paths_in_repo = [members[r] for r in relative_paths]
                remote = self._remote_files(hub, repo, paths_in_repo, revision)
                missing = [r for r in relative_paths if members[r] not in remote]
                if missing and revision is not None:
                    head = self._remote_files(hub, repo, [members[r] for r in missing], None)
                    missing = [r for r in missing if members[r] not in head]
                stale += missing
        return sorted(stale)

    def _find_stale_pointers(self) -> PointerPruneResult:
        """The pointers of tracked files (the ones ``status_report`` shows) whose pinned version is
        gone from the Hub (``stale``), with ``ok=False`` and ``errors`` when any pointer could not
        be checked. Never raises."""
        result = PointerPruneResult(ok=False)
        readable: list[str] = []
        for artifact in self.registry.pointer_artifacts():
            if read_pointer(self.registry.root / artifact) is None:
                result.errors.append(f"{artifact}{POINTER_SUFFIX}: unreadable pointer")
            else:
                readable.append(artifact)
        try:
            result.stale = [p + POINTER_SUFFIX for p in self._stale_among(readable)]
        except Exception as exc:
            result.errors.append(self._error_text(exc))
        result.ok = not result.errors
        return result

    def prune_pointers(self, *, dry_run: bool = True) -> PointerPruneResult:
        """Find the ``.hfref`` pointers of tracked files whose version is no longer on the Hub;
        delete them unless ``dry_run``.

        A pointer is stale when its path is missing from the commit it records (the repo's current
        commit for a pointer without one), so a pointer whose version can still be fetched stays,
        even when the file is gone from the latest commit. An unreadable
        pointer, a path with no repo route, or any Hub error makes the result ``ok=False`` and
        nothing is deleted. Never raises on network errors.
        """
        result = self._find_stale_pointers()
        if not result.ok:
            logger.warning(f"prune_pointers: nothing removed, {len(result.errors)} problem(s)")
        elif not dry_run:
            for relative_path in result.stale:
                (self.registry.root / relative_path).unlink(missing_ok=True)
                result.removed.append(relative_path)
            if result.removed:
                logger.info(f"removed {len(result.removed)} stale pointer(s)")
        return result

    def status(self, key: str, **fields: Any) -> list[FileStatus]:
        """One ``FileStatus`` per file of the key."""
        return self._status_paths(self._key_paths(key, **fields))

    @_sharing_hashes
    def _status_paths(self, paths: Sequence[Path]) -> list[FileStatus]:
        """Classify each path against the Hub's latest commit and this machine's base (see
        ``hubshelf.state``): ``in_sync``; ``local_newer`` (changed here since the base),
        ``remote_changed`` (changed on the Hub since the base) or ``diverged`` (both, or differing
        with no base); ``remote_deleted`` (here with a base, gone from the Hub); ``remote_only``,
        ``local_only`` or ``missing``.

        When the Hub cannot be reached every row is ``unknown`` (with a warning); a path with no
        configured repo is ``unknown`` with a note.
        """
        relative_paths = self._relative_paths(paths)
        rows: dict[str, FileStatus] = {}
        routable = self._routable(relative_paths, rows)
        try:
            for repo, members in self._group(routable).items():
                self._status_group(repo, members, rows)
        except Exception as exc:
            logger.warning(f"Hub not reachable ({self._error_text(exc)}); status is unknown")
            for relative_path in routable:
                rows.setdefault(
                    relative_path, FileStatus(relative_path, UNKNOWN, note="Hub not reachable")
                )
        return [rows[relative_path] for relative_path in relative_paths]

    def _routable(self, relative_paths: Sequence[str], rows: dict[str, FileStatus]) -> list[str]:
        """The paths that have a configured repo; each of the others gets an ``unknown`` row in
        ``rows`` with the reason."""
        routable: list[str] = []
        for relative_path in relative_paths:
            try:
                self.route(relative_path)
                routable.append(relative_path)
            except ValueError as exc:
                rows[relative_path] = FileStatus(relative_path, UNKNOWN, note=str(exc))
        return routable

    def _status_group(
        self, repo: Repo, members: Mapping[str, str], rows: dict[str, FileStatus]
    ) -> None:
        """Compare one repo's files with the Hub (``members``: root-relative path -> path in repo)
        and add a row to ``rows`` for each."""
        hub = self._hub(repo)
        revision = self._revision(hub, repo)
        remote = self._remote_files(hub, repo, list(members.values()), revision)
        bases = load_bases(self.registry.root)
        in_sync: dict[str, Base] = {}
        for relative_path, path_in_repo in members.items():
            remote_file = remote.get(path_in_repo)
            row, digest = status_row(
                relative_path,
                self.registry.root / relative_path,
                remote_file,
                bases.get(relative_path),
                self._sha256,
            )
            rows[relative_path] = row
            if row.state == IN_SYNC and digest and remote_file is not None:
                in_sync[relative_path] = Base(
                    digest, remote_file.size, remote_file.blob_id, revision
                )
        # equal here and on the Hub: that version is the base from now on
        record_bases(self.registry.root, in_sync)

    @_sharing_hashes
    def status_report(
        self, only: Sequence[Path] | None = None, *, remote: bool = False
    ) -> StatusReport:
        """Like ``git status`` for the whole root: a row per tracked file or pointer, the files
        under a routed folder that match no key (``untracked``), and the pointers whose file is
        gone from the Hub (``stale_pointers``). ``only`` limits it to those files or folders. With
        ``remote`` it also lists the tracked files on the Hub that this machine has neither as a
        file nor as a pointer (``remote_only`` rows), which is how a fresh machine finds out what
        to fetch; that costs one ``list_repo_files`` call per repo."""
        on_disk = set(self.registry.tracked_files())
        known = on_disk | set(self.registry.pointer_artifacts())
        unlisted: list[FileStatus] = []
        if remote:
            found, unlisted = self._tracked_on_the_hub()
            known |= set(found)
        relative_paths = sorted(known)
        untracked = [p for p in self.registry.untracked_files() if self._is_routed(p)]
        if only is not None:
            relative_paths = self._within(relative_paths, only)
            untracked = self._within(untracked, only)
        rows = self._status_paths([self.registry.root / p for p in relative_paths])
        gone = [
            r.relative_path for r in rows if r.state == MISSING and r.relative_path not in on_disk
        ]
        stale = set(self._stale_pointers_of(gone))
        return StatusReport(
            rows=[*(r for r in rows if r.relative_path not in stale), *unlisted],
            untracked=untracked,
            stale_pointers=[p + POINTER_SUFFIX for p in sorted(stale)],
        )

    def _stale_pointers_of(self, gone: Sequence[str]) -> list[str]:
        """Among pointers whose file is gone from the Hub's latest commit, those whose pinned
        version is gone too (see ``prune_pointers``); all of them when that cannot be checked."""
        if not gone:
            return []
        try:
            return self._stale_among(gone)
        except Exception as exc:
            logger.warning(f"pinned versions not checked ({self._error_text(exc)})")
            return list(gone)

    def _tracked_on_the_hub(self) -> tuple[list[str], list[FileStatus]]:
        """Root-relative paths of the tracked files in every configured repo (its latest commit),
        mapped back through the routes, and an ``unknown`` row per repo that could not be
        listed."""
        found: list[str] = []
        unlisted: list[FileStatus] = []
        for prefix, repo in self.routes.items():
            try:
                hub = self._hub(repo)
                paths_in_repo = hub.list_repo_files(repo.repo_id, repo_type=repo.repo_type)
            except Exception as exc:
                note = f"could not list the repo ({self._error_text(exc)})"
                unlisted.append(FileStatus(repo.repo_id, UNKNOWN, note=note))
                continue
            for path_in_repo in paths_in_repo:
                if repo.strip_prefix and prefix:
                    relative_path = f"{prefix.rstrip('/')}/{path_in_repo}"
                else:
                    relative_path = path_in_repo
                if not _is_under(prefix, relative_path) or not self.registry.is_tracked(
                    relative_path
                ):
                    continue
                if self.route(relative_path) == (repo, path_in_repo):  # not another route's file
                    found.append(relative_path)
        return found, unlisted

    def _within(self, relative_paths: Sequence[str], only: Sequence[Path]) -> list[str]:
        """The root-relative paths that are one of the files or folders in ``only``."""
        keep = ["" if k == "." else k for k in (self.registry.relative_path(p) for p in only)]
        return [p for p in relative_paths if any(_is_under(k, p) for k in keep)]

    @_sharing_hashes
    def verify_tracked(self, only: Sequence[Path] | None = None) -> PushResult:
        """``verify`` for every tracked file on disk (``only`` limits it to those files or
        folders): ``verified`` lists those equal to their Hub copy, ``errors`` the others and why.
        Never raises on network errors."""
        relative_paths = self.registry.tracked_files()
        if only is not None:
            relative_paths = self._within(relative_paths, only)
        routed = [p for p in relative_paths if self._is_routed(p)]
        if not routed:
            result = PushResult(ok=True)
        else:
            result = self._verify_paths([self.registry.root / p for p in routed])
        unrouted = [p for p in relative_paths if p not in routed]
        result.errors += [f"{p}: no Hub repo is configured for this path" for p in unrouted]
        result.ok = result.ok and not unrouted
        return result

    @_sharing_hashes
    def cleanup_tracked(self, only: Sequence[Path] | None = None) -> PushResult:
        """Verify every tracked file on disk (``only`` limits it), then remove the ones found equal
        on the Hub, leaving a ``.hfref`` pointer for each (see ``cleanup``). The others stay and
        are listed in ``errors``, which makes the result not ok."""
        result = self.verify_tracked(only)
        confirmed = PushResult(ok=True, verified=result.verified, revisions=result.revisions)
        verified_paths = [self.registry.root / p for p in result.verified]
        result.cleaned = self._cleanup_paths(verified_paths, confirmed)
        return result

    @_sharing_hashes
    def fetch_tracked(
        self,
        only: Sequence[Path] | None = None,
        *,
        enable: bool | None = None,
        latest: bool = False,
        update: bool = False,
    ) -> FetchResult:
        """``fetch`` for tracked files, as the command line uses it. Each entry of ``only`` is a
        tracked file (here, as a pointer, or on the Hub only) or a folder, which stands for the
        tracked files under it here, as pointers and on the Hub; anything else makes the result not
        ok and nothing is fetched. Without ``only``, every tracked file here (useful with
        ``update``). The ``.done`` marker of each fetched file comes too, as with ``fetch``."""
        if only is None:
            relative_paths = self.registry.tracked_files()
        else:
            try:
                relative_paths = self._expand_tracked(only)
            except ValueError as exc:
                logger.warning(f"fetch refused: {exc}")
                return FetchResult(None, False, error=str(exc))
        paths = [self.registry.root / p for p in relative_paths]
        result = self.fetch_paths(paths, enable=enable, latest=latest, update=update)
        if result.ok and result.downloaded:
            self._complete_markers(result)
        return result

    def _expand_tracked(self, only: Sequence[Path]) -> list[str]:
        """The tracked root-relative paths ``only`` stands for (see ``fetch_tracked``); raises
        ``ValueError`` naming the entries that are not tracked files and hold no tracked file, or
        when a repo could not be listed to expand a folder."""
        files: list[str] = []
        folders: list[str] = []
        for path in only:
            relative_path = self.registry.relative_path(path)
            relative_path = "" if relative_path == "." else relative_path
            if relative_path and self.registry.is_tracked(relative_path):
                files.append(relative_path)
            else:
                folders.append(relative_path)
        if folders:
            found, unlisted = self._tracked_on_the_hub()
            if unlisted:
                raise ValueError("; ".join(f"{r.relative_path}: {r.note}" for r in unlisted))
            known = sorted(
                {*self.registry.tracked_files(), *self.registry.pointer_artifacts(), *found}
            )
            if empty := [k for k in folders if not any(_is_under(k, p) for p in known)]:
                raise ValueError(
                    f"not tracked (matches no key, holds no tracked file): {', '.join(empty)}"
                )
            files += [p for p in known if any(_is_under(k, p) for k in folders)]
        return list(dict.fromkeys(files))

    def _complete_markers(self, result: FetchResult) -> None:
        """After a fetch: bring the ``.done`` marker of each fetched file that is missing here, and
        leave out a fetched marker that describes another version of its file (see ``fetch``)."""
        fetched = list(result.downloaded)
        wanted = [
            self.registry.root / (p + MARKER_SUFFIX)
            for p in fetched
            if not p.endswith(MARKER_SUFFIX) and self.registry.is_tracked(p + MARKER_SUFFIX)
        ]
        self._fetch_markers(wanted, result)
        for marker in fetched:
            main = marker.removesuffix(MARKER_SUFFIX)
            if marker != main and self.registry.is_tracked(main):
                self._drop_marker_of_another_version(marker, main, result, {})

    def _is_routed(self, relative_path: str) -> bool:
        try:
            self.route(relative_path)
        except ValueError:
            return False
        return True

    @_sharing_hashes
    def push_tracked(
        self,
        only: Sequence[Path] | None = None,
        *,
        message: str | None = None,
        cleanup: bool = False,
        force: bool = False,
    ) -> PushResult:
        """Push the tracked files that ``status_report`` lists as new or changed here (``only``
        limits it to those files or folders); untracked files are never uploaded. Nothing is
        pushed when any file's state is unknown (no repo for its path, or the Hub cannot be
        reached), or when any file changed on the Hub (``remote_changed``, ``diverged``) unless
        ``force=True``, which pushes those too."""
        report = self.status_report(only)
        unknown = [r for r in report.rows if r.state == UNKNOWN]
        if unknown:
            errors = [f"{r.relative_path}: {r.note or 'state unknown'}" for r in unknown]
            return PushResult(ok=False, errors=errors)
        if (conflicts := report.conflicts()) and not force:
            errors = [f"{r.relative_path}: {r.note}; {ADVICE[r.state]}" for r in conflicts]
            return PushResult(ok=False, errors=errors)
        to_push = [self.registry.root / p for p in report.to_push(force)]
        if not to_push:
            return PushResult(ok=True)
        return self._push_paths(to_push, message=message, cleanup=cleanup, force=force)

    def probe(self) -> list[RepoProbe]:
        """Reachability and visibility of every configured repo (one read-only call each). Never
        raises."""
        out: list[RepoProbe] = []
        for repo in dict.fromkeys(self.routes.values()):
            try:
                info = self._hub(repo).repo_info(repo.repo_id, repo_type=repo.repo_type)
                out.append(
                    RepoProbe(repo.repo_id, repo.repo_type, private=getattr(info, "private", None))
                )
            except Exception as exc:
                out.append(RepoProbe(repo.repo_id, repo.repo_type, error=type(exc).__name__))
        return out
