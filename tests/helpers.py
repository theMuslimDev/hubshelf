"""Shared test helpers: a fake Hub (no network), a store wired to it, and a small project."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hubshelf.env import token_variable
from hubshelf.hashing import git_blob_sha1
from hubshelf.hub import HubStore, Repo
from hubshelf.registry import Entry, Registry

TEMPLATES: dict[str, str | Entry] = {
    "model.best": Entry("models/{name}/best.safetensors", sidecars=(".json",)),
    "results.csv": "results/{name}_seed{seed}.csv",
    "plain": "misc/plain.txt",
}
MODELS = Repo("your-user/your-models", "model", strip_prefix=True)
RESULTS = Repo("your-user/your-results", "dataset")
ROUTES = {"models": MODELS, "results": RESULTS}
CSV_KEY = "results.csv"  # results/{name}_seed{seed}.csv in the results repo
PROJECT_TOKEN = "hf_" + "PROJECT" * 5  # built at run time so no token-shaped literal is stored
# Cleared by tests that read tokens, so this machine's own settings cannot leak in.
TOKEN_SETTINGS = (
    token_variable(RESULTS.repo_id),
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUBSHELF_ENV",
    "HUBSHELF_CONFIG",
)


INITIAL_SHA = "c0ffee" * 6  # the head of a repo nothing was committed to yet
LFS_THRESHOLD = 1024  # bytes; files this large or larger are stored as LFS and report a sha256


class FakeHTTPError(OSError):
    """Shaped like ``huggingface_hub``'s ``HfHubHTTPError``: an ``OSError`` with a response."""

    def __init__(self, status_code: int, message: str = "") -> None:
        super().__init__(message or f"HTTP {status_code}")
        self.response = SimpleNamespace(status_code=status_code)


class FakeHub:
    """Minimal stand-in for ``HfApi``: a commit history per repo, a call log and an optional
    failure.

    Every ``put`` or ``create_commit`` makes a new commit with its own sha; ``revision=None`` means
    the repo's latest commit. As on the real Hub (checked 2026-11-28), ``get_paths_info`` at an
    unknown revision finds nothing and a download at one raises a 404. A file of at least
    ``lfs_threshold`` bytes is reported as LFS (with a sha256), a smaller one with its git blob id.
    """

    def __init__(
        self,
        private: bool = True,
        fail: Exception | None = None,
        lfs_threshold: int = LFS_THRESHOLD,
    ) -> None:
        self.history: dict[str, dict[str, dict[str, bytes]]] = {}  # repo id -> sha -> files
        self.heads: dict[str, str] = {}  # repo id -> latest sha
        self.sha = INITIAL_SHA  # the latest commit in any repo
        self.private = private
        self.fail = fail
        self.lfs_threshold = lfs_threshold
        self.calls: list[str] = []
        self.corrupt = False
        self.commit_errors: list[Exception | None] = []  # one per create_commit call, in order

    @property
    def repos(self) -> dict[str, dict[str, bytes]]:
        """The latest files of each repo, for assertions."""
        return {repo_id: self.files(repo_id) for repo_id in self.history}

    def files(self, repo_id: str, revision: str | None = None) -> dict[str, bytes]:
        """The files of ``repo_id`` at ``revision`` (default: the latest commit)."""
        commits = self.history.setdefault(repo_id, {INITIAL_SHA: {}})
        sha = revision or self.heads.get(repo_id, INITIAL_SHA)
        if sha not in commits:
            raise FakeHTTPError(404, f"revision {sha} not found in {repo_id}")
        return commits[sha]

    def commit(self, repo_id: str, changes: dict[str, bytes]) -> str:
        """A new commit of ``repo_id`` with ``changes`` (path -> bytes) over its latest files."""
        files = {**self.files(repo_id), **changes}
        self.sha = hashlib.sha1((self.sha + repo_id).encode(), usedforsecurity=False).hexdigest()
        self.history[repo_id][self.sha] = files
        self.heads[repo_id] = self.sha
        return self.sha

    def put(self, repo_id: str, path: str, data: bytes) -> str:
        """Commit one file, as if another machine had pushed it; returns the new sha."""
        return self.commit(repo_id, {path: data})

    def delete(self, repo_id: str, path: str) -> str:
        """Commit the removal of one file, as the Hub's web UI does; returns the new sha."""
        files = {p: data for p, data in self.files(repo_id).items() if p != path}
        sha = self.commit(repo_id, {})
        self.history[repo_id][sha] = files
        return sha

    def _check(self, name: str) -> None:
        self.calls.append(name)
        if self.fail is not None:
            raise self.fail

    def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
        self._check("repo_info")
        return SimpleNamespace(sha=self.heads.get(repo_id, INITIAL_SHA), private=self.private)

    def get_paths_info(
        self,
        repo_id: str,
        paths: list[str],
        repo_type: str = "model",
        revision: str | None = None,
        expand: bool = False,
    ) -> list[Any]:
        self._check("get_paths_info")
        if revision is not None and revision not in self.history.get(repo_id, {}):
            return []  # the real Hub answers an unknown revision with no entries, not an error
        files = self.files(repo_id, revision)
        out: list[Any] = []
        for p in paths:
            data = files.get(p)
            if data is None:
                continue
            lfs = (
                SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
                if len(data) >= self.lfs_threshold
                else None
            )
            out.append(
                SimpleNamespace(path=p, size=len(data), lfs=lfs, blob_id=git_blob_sha1(data))
            )
        return out

    def list_repo_files(
        self, repo_id: str, revision: str | None = None, repo_type: str = "model"
    ) -> list[str]:
        self._check("list_repo_files")
        return sorted(self.files(repo_id, revision))

    def create_commit(
        self,
        repo_id: str,
        ops: list[Any],
        repo_type: str = "model",
        commit_message: str = "",
        parent_commit: str | None = None,
    ) -> Any:
        self._check("create_commit")
        if self.commit_errors and (err := self.commit_errors.pop(0)) is not None:
            raise err
        if parent_commit is not None and parent_commit != self.heads.get(repo_id, INITIAL_SHA):
            raise FakeHTTPError(412, f"{repo_id}: parent commit {parent_commit} is not the head")
        changes = {op.path_in_repo: Path(op.path_or_fileobj).read_bytes() for op in ops}
        return SimpleNamespace(oid=self.commit(repo_id, changes))

    def download(
        self, repo_id: str, repo_type: str, path_in_repo: str, revision: str | None, local_dir: Path
    ) -> Path:
        self._check("download")
        data = self.files(repo_id, revision)[path_in_repo]
        out = local_dir / path_in_repo
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data[:-1] + b"X" if self.corrupt else data)
        return out


def bomb(*_a: Any, **_k: Any) -> Any:
    raise AssertionError("network used")


def make(root: Path, hub: FakeHub | None = None, **kw: Any) -> tuple[Registry, HubStore, FakeHub]:
    """A registry under ``root`` and a store wired to a fake hub (or a bomb when none is wanted)."""
    hub = hub or FakeHub()
    reg = Registry(TEMPLATES, root)
    store = HubStore(reg, ROUTES, api=hub, download=hub.download, **kw)
    return reg, store, hub


def write_project(root: Path) -> Path:
    """A project at ``root``: ``hubshelf.toml`` with the results repo, and an owner-only ``.env``
    holding that repo's token. Returns the config path."""
    config_path = root / "hubshelf.toml"
    config_path.write_text(
        f'[repos.results]\nrepo_id = "{RESULTS.repo_id}"\ntype = "dataset"\n', encoding="utf-8"
    )
    env_path = root / ".env"
    env_path.write_text(f"{token_variable(RESULTS.repo_id)}={PROJECT_TOKEN}\n", encoding="utf-8")
    env_path.chmod(0o600)
    return config_path
