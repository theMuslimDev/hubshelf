"""The fake Hub itself: commit history, revisions and LFS by size."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpers import INITIAL_SHA, RESULTS, FakeHTTPError, FakeHub

REPO = RESULTS.repo_id


def test_every_put_is_a_commit_and_old_revisions_stay_readable(tmp_path: Path) -> None:
    hub = FakeHub()
    assert hub.repo_info(REPO).sha == INITIAL_SHA and hub.files(REPO) == {}
    v1 = hub.put(REPO, "a.csv", b"v1")
    v2 = hub.put(REPO, "a.csv", b"version 2")
    assert v1 != v2 and hub.repo_info(REPO).sha == v2 == hub.sha
    assert hub.download(REPO, "dataset", "a.csv", v1, tmp_path / "old").read_bytes() == b"v1"
    latest = hub.download(REPO, "dataset", "a.csv", None, tmp_path / "new")
    assert latest.read_bytes() == b"version 2"
    [old_entry] = hub.get_paths_info(REPO, ["a.csv"], revision=v1)
    [new_entry] = hub.get_paths_info(REPO, ["a.csv"])
    assert old_entry.size == 2 and new_entry.size == 9


def test_each_repo_has_its_own_head() -> None:
    hub = FakeHub()
    first = hub.put(REPO, "a.csv", b"a")
    other = hub.put("your-user/other", "b.csv", b"b")
    assert hub.repo_info(REPO).sha == first and hub.repo_info("your-user/other").sha == other


def test_an_unknown_revision_finds_nothing_and_its_download_is_a_404(tmp_path: Path) -> None:
    hub = FakeHub()
    hub.put(REPO, "a.csv", b"a")
    assert hub.get_paths_info(REPO, ["a.csv"], revision="f" * 40) == []  # as the real Hub does
    with pytest.raises(FakeHTTPError) as caught:
        hub.download(REPO, "dataset", "a.csv", "f" * 40, tmp_path)
    assert caught.value.response.status_code == 404


def test_lfs_is_decided_by_size() -> None:
    hub = FakeHub(lfs_threshold=4)
    hub.put(REPO, "small.bin", b"abc")
    hub.put(REPO, "large.csv", b"abcd")
    small, large = hub.get_paths_info(REPO, ["small.bin", "large.csv"])
    assert small.lfs is None and small.blob_id
    assert large.lfs is not None and len(large.lfs.sha256) == 64


def test_a_commit_on_a_stale_parent_is_refused(tmp_path: Path) -> None:
    hub = FakeHub()
    base = hub.put(REPO, "a.csv", b"a")
    hub.put(REPO, "a.csv", b"b")
    local = tmp_path / "a.csv"
    local.write_bytes(b"c")
    op = type("Op", (), {"path_in_repo": "a.csv", "path_or_fileobj": str(local)})()
    with pytest.raises(FakeHTTPError) as caught:
        hub.create_commit(REPO, [op], parent_commit=base)
    assert caught.value.response.status_code == 412 and hub.files(REPO)["a.csv"] == b"b"
