"""Offline demo: a registry, a marker, push, verify, cleanup, a pointer file and a fetch, against a
fake Hub.

Run it from the repository folder::

    python examples/offline_demo.py

Everything happens in a temp folder and in memory. The ``InMemoryHub`` below stands in for
``HfApi``; with the real thing you would drop the ``api=`` and ``download=`` arguments and set
``HF_TOKEN_<NAME>`` in ``.env``.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hubshelf import HubStore, Registry, Repo
from hubshelf.hashing import git_blob_sha1


class InMemoryHub:
    """The four calls HubStore makes, answered from a dict."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def repo_info(self, repo_id: str, repo_type: str = "model") -> Any:
        return SimpleNamespace(sha="0123456789ab" * 3, private=True)

    def get_paths_info(self, repo_id: str, paths: list[str], **_kw: Any) -> list[Any]:
        found: list[Any] = []
        for p in paths:
            if p in self.files:
                data = self.files[p]
                lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
                found.append(
                    SimpleNamespace(path=p, size=len(data), lfs=lfs, blob_id=git_blob_sha1(data))
                )
        return found

    def create_commit(self, repo_id: str, ops: list[Any], **_kw: Any) -> Any:
        for op in ops:
            self.files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
        return SimpleNamespace(oid="fedcba987654" * 3)

    def download(
        self,
        repo_id: str,
        repo_type: str,
        path_in_repo: str,
        revision: str | None,
        local_dir: Path,
    ) -> Path:
        out = local_dir / path_in_repo
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.files[path_in_repo])
        return out


def main() -> None:
    hub = InMemoryHub()
    with tempfile.TemporaryDirectory() as tmp:
        reg = Registry({"results.sweep": "results/sweep_seed{seed}.csv"}, root=Path(tmp))
        store = HubStore(
            reg, Repo("your-user/your-results", "dataset"), api=hub, download=hub.download
        )

        with reg.atomic("results.sweep", seed=1) as tmp_path:  # temp file, renamed on success
            tmp_path.write_text("sigma,loss\n0.1,0.52\n0.2,0.61\n", encoding="utf-8")
        reg.mark_complete("results.sweep", {"rows": 2}, seed=1)
        print(
            "local state:",
            reg.state("results.sweep", seed=1),
            "| complete:",
            reg.is_complete("results.sweep", seed=1),
        )

        # raise_for_error() stops the script on a failed push instead of carrying on silently.
        pushed = store.push(
            "results.sweep", message="add sweep seed 1", cleanup=True, seed=1
        ).raise_for_error()
        print(
            "push ok:",
            pushed.ok,
            "| verified:",
            len(pushed.verified),
            "| cleaned:",
            pushed.cleaned,
        )
        print(
            "local state:",
            reg.state("results.sweep", seed=1),
            "| complete:",
            reg.is_complete("results.sweep", seed=1),
        )
        print("status:", [s.state for s in store.status("results.sweep", seed=1)])

        # Network reads are opt-in.
        fetched = store.fetch("results.sweep", enable=True, seed=1).raise_for_error()
        print("fetch ok:", fetched.ok, "| local state:", reg.state("results.sweep", seed=1))
        print("status:", [s.state for s in store.status("results.sweep", seed=1)])


if __name__ == "__main__":
    main()
