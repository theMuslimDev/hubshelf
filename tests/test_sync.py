"""Two machines, one Hub: base versions keep one machine from overwriting the other's newer push."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from helpers import CSV_KEY, RESULTS, FakeHub, make
from hubshelf import HubStore, Registry
from hubshelf.cli import render_status
from hubshelf.pointers import Pointer, pointer_path, write_pointer
from hubshelf.results import (
    DIVERGED,
    IN_SYNC,
    LOCAL_NEWER,
    LOCAL_ONLY,
    MISSING,
    REMOTE_CHANGED,
    REMOTE_DELETED,
    REMOTE_ONLY,
    RemoteFile,
)
from hubshelf.state import Base, load_bases, state_path
from hubshelf.sync import status_row

FIELDS: dict[str, Any] = {"name": "metrics", "seed": 1}
PATH_IN_REPO = "results/metrics_seed1.csv"


def _machine(root: Path, hub: FakeHub) -> tuple[Registry, HubStore, Path]:
    reg, store, _ = make(root, hub=hub)
    csv = reg.resolve(CSV_KEY, **FIELDS)
    csv.parent.mkdir(parents=True, exist_ok=True)
    return reg, store, csv


def _state(store: HubStore) -> str:
    [row] = store.status(CSV_KEY, **FIELDS)
    return row.state


def _two_machines(tmp_path: Path) -> tuple[FakeHub, HubStore, Path, HubStore, Path]:
    """The GPU box pushed v1 and the Mac fetched it: both have v1 as their base."""
    hub = FakeHub()
    _gpu_reg, gpu, gpu_csv = _machine(tmp_path / "gpu", hub)
    _mac_reg, mac, mac_csv = _machine(tmp_path / "mac", hub)
    gpu_csv.write_text("v1\n")
    assert gpu.push(CSV_KEY, **FIELDS).ok
    mac_csv.unlink(missing_ok=True)
    assert mac.fetch(CSV_KEY, enable=True, **FIELDS).ok and mac_csv.read_text() == "v1\n"
    return hub, gpu, gpu_csv, mac, mac_csv


def test_a_stale_machine_cannot_overwrite_a_newer_push(tmp_path: Path) -> None:
    hub, gpu, gpu_csv, mac, mac_csv = _two_machines(tmp_path)
    gpu_csv.write_text("v2, a rerun on the GPU box\n")
    assert _state(gpu) == LOCAL_NEWER and gpu.push(CSV_KEY, **FIELDS).ok
    assert _state(mac) == REMOTE_CHANGED, "the Mac still has v1, the Hub has v2"
    refused = mac.push(CSV_KEY, **FIELDS)
    assert not refused.ok and "fetch --update" in refused.errors[0]
    assert hub.files(RESULTS.repo_id)[PATH_IN_REPO] == b"v2, a rerun on the GPU box\n"
    assert mac.fetch(CSV_KEY, enable=True, **FIELDS).downloaded == [], "plain fetch keeps files"
    updated = mac.fetch(CSV_KEY, enable=True, update=True, **FIELDS)
    assert updated.ok and updated.downloaded == [mac.registry.relative_path(mac_csv)]
    assert mac_csv.read_text() == "v2, a rerun on the GPU box\n" and _state(mac) == IN_SYNC


def test_changes_in_both_places_are_diverged_and_need_force(tmp_path: Path) -> None:
    hub, gpu, gpu_csv, mac, mac_csv = _two_machines(tmp_path)
    gpu_csv.write_text("v2 from the GPU box\n")
    assert gpu.push(CSV_KEY, **FIELDS).ok
    mac_csv.write_text("v3 edited on the Mac\n")
    assert _state(mac) == DIVERGED
    assert not mac.push(CSV_KEY, **FIELDS).ok
    not_updated = mac.fetch(CSV_KEY, enable=True, update=True, **FIELDS)
    assert not not_updated.ok and not_updated.error and "push --force" in not_updated.error
    assert mac_csv.read_text() == "v3 edited on the Mac\n", "a diverged file is never replaced"
    assert mac.push(CSV_KEY, force=True, **FIELDS).ok
    assert hub.files(RESULTS.repo_id)[PATH_IN_REPO] == b"v3 edited on the Mac\n"
    assert _state(mac) == IN_SYNC and _state(gpu) == REMOTE_CHANGED


def test_a_differing_file_never_seen_here_is_diverged(tmp_path: Path) -> None:
    hub = FakeHub()
    hub.put(RESULTS.repo_id, PATH_IN_REPO, b"made elsewhere\n")
    _reg, store, csv = _machine(tmp_path, hub)
    csv.write_text("made here\n")
    [row] = store.status(CSV_KEY, **FIELDS)
    assert row.state == DIVERGED and "never fetched or pushed" in row.note
    assert not store.push(CSV_KEY, **FIELDS).ok
    assert store.push(CSV_KEY, force=True, **FIELDS).ok


def test_an_equal_file_gets_its_base_from_status(tmp_path: Path) -> None:
    hub = FakeHub()
    hub.put(RESULTS.repo_id, PATH_IN_REPO, b"same\n")
    reg, store, csv = _machine(tmp_path, hub)
    csv.write_text("same\n")
    assert _state(store) == IN_SYNC
    assert reg.relative_path(csv) in load_bases(reg.root)
    hub.put(RESULTS.repo_id, PATH_IN_REPO, b"newer\n")
    assert _state(store) == REMOTE_CHANGED, "not diverged: this machine had seen 'same'"


def test_push_tracked_refuses_while_any_file_conflicts(tmp_path: Path) -> None:
    hub, gpu, gpu_csv, mac, mac_csv = _two_machines(tmp_path)
    gpu_csv.write_text("v2\n")
    assert gpu.push(CSV_KEY, **FIELDS).ok
    other = mac_csv.with_name("other_seed1.csv")
    other.write_text("new here\n")
    refused = mac.push_tracked()
    assert not refused.ok and refused.pushed == [] and "metrics_seed1.csv" in refused.errors[0]
    assert "results/other_seed1.csv" not in hub.files(RESULTS.repo_id), "nothing was pushed"
    forced = mac.push_tracked(force=True)
    assert forced.ok and forced.pushed == ["results/other_seed1.csv"]
    assert hub.files(RESULTS.repo_id)[PATH_IN_REPO] == b"v2\n", "force never reverts the Hub"


def test_force_keeps_only_your_edits_and_never_reverts_a_hub_only_change(tmp_path: Path) -> None:
    hub, gpu, gpu_a, mac, mac_a = _two_machines(tmp_path)
    gpu_b, mac_b = gpu_a.with_name("b_seed1.csv"), mac_a.with_name("b_seed1.csv")
    gpu_b.write_text("b v1\n")
    assert gpu.push_tracked().ok
    mac_b.unlink(missing_ok=True)
    assert mac.fetch_paths([mac_b], enable=True).ok
    gpu_a.write_text("a v2 from the GPU box\n")
    gpu_b.write_text("b v2 from the GPU box\n")
    assert gpu.push_tracked().ok
    mac_b.write_text("b v3 edited on the Mac\n")  # a stays untouched on the Mac
    forced = mac.push_tracked(force=True)
    assert forced.ok and forced.pushed == ["results/b_seed1.csv"]
    files = hub.files(RESULTS.repo_id)
    assert files[PATH_IN_REPO] == b"a v2 from the GPU box\n", "a was not changed here"
    assert files["results/b_seed1.csv"] == b"b v3 edited on the Mac\n"
    by_key = mac.push(CSV_KEY, force=True, **FIELDS)
    assert not by_key.ok and by_key.pushed == [] and "fetch --update" in by_key.errors[0]
    assert hub.files(RESULTS.repo_id)[PATH_IN_REPO] == b"a v2 from the GPU box\n"


def test_commits_name_the_commit_they_were_compared_with(tmp_path: Path) -> None:
    hub = FakeHub()
    head = hub.put(RESULTS.repo_id, "results/seen.csv", b"x")
    _reg, store, csv = _machine(tmp_path, hub)
    csv.write_text("rows\n")
    parents: list[str | None] = []
    commit = hub.create_commit

    def recording_commit(*args: Any, parent_commit: str | None = None, **kwargs: Any) -> Any:
        parents.append(parent_commit)
        return commit(*args, parent_commit=parent_commit, **kwargs)

    hub.create_commit = recording_commit
    assert store.push(CSV_KEY, **FIELDS).ok and parents == [head]


def test_the_state_folder_ignores_itself_and_is_never_tracked(tmp_path: Path) -> None:
    _hub, gpu, _gpu_csv, _mac, _mac_csv = _two_machines(tmp_path)
    root = gpu.registry.root
    path = state_path(root)
    assert path == root / ".hubshelf" / "state.json"
    assert (path.parent / ".gitignore").read_text().splitlines()[-1] == "*"
    record = json.loads(path.read_text())["files"]["results/metrics_seed1.csv"]
    assert set(record) == {"sha256", "size", "blob_id", "revision"}
    report = gpu.status_report()
    assert not any(".hubshelf" in p for p in [*report.untracked, *report.to_push()])


def test_rerunning_a_step_after_cleanup_never_brings_the_old_version_back(tmp_path: Path) -> None:
    _hub, gpu, gpu_csv, mac, mac_csv = _two_machines(tmp_path)
    verified = mac.verify(CSV_KEY, **FIELDS)
    assert mac.cleanup(CSV_KEY, verified, **FIELDS) and pointer_path(mac_csv).exists()
    with mac.registry.atomic(CSV_KEY, **FIELDS) as tmp:  # the step runs again on the Mac
        tmp.write_text("v2 from a rerun on the Mac\n")
    assert not pointer_path(mac_csv).exists(), "the file is local again: its pointer is gone"
    assert mac.push(CSV_KEY, **FIELDS).ok
    assert gpu.fetch(CSV_KEY, enable=True, update=True, **FIELDS).ok
    gpu_csv.write_text("v3 from the GPU box\n")
    assert gpu.push(CSV_KEY, **FIELDS).ok
    updated = mac.fetch(CSV_KEY, enable=True, update=True, **FIELDS)
    assert updated.ok and mac_csv.read_text() == "v3 from the GPU box\n"


def test_a_pointer_next_to_a_present_file_does_not_pin_an_update(tmp_path: Path) -> None:
    hub, gpu, gpu_csv, mac, mac_csv = _two_machines(tmp_path)
    v1_revision = hub.heads[RESULTS.repo_id]
    gpu_csv.write_text("v2 from the GPU box\n")
    assert gpu.push(CSV_KEY, **FIELDS).ok
    # a pointer to v1 arrives next to the present file, as a git pull of committed pointers does
    write_pointer(
        mac_csv, Pointer(PATH_IN_REPO, hashlib.sha256(b"v1\n").hexdigest(), 3, v1_revision)
    )
    updated = mac.fetch(CSV_KEY, enable=True, update=True, **FIELDS)
    assert updated.ok and mac_csv.read_text() == "v2 from the GPU box\n"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX folder permissions")
def test_a_state_file_that_cannot_be_written_never_breaks_fetch_or_verify(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _hub, gpu, gpu_csv, mac, mac_csv = _two_machines(tmp_path)
    gpu_csv.write_text("v2\n")
    assert gpu.push(CSV_KEY, **FIELDS).ok
    state_folder = state_path(mac.registry.root).parent
    state_folder.chmod(0o500)  # read-only, like a full disk or a read-only mount
    try:
        updated = mac.fetch(CSV_KEY, enable=True, update=True, **FIELDS)
        verified = mac.verify(CSV_KEY, **FIELDS)
    finally:
        state_folder.chmod(0o700)
    assert updated.ok and updated.downloaded and mac_csv.read_text() == "v2\n"
    assert verified.ok
    assert any("not saved" in message for message in caplog.messages)
    assert load_bases(mac.registry.root)[mac.registry.relative_path(mac_csv)].size == 3, (
        "the old base stays: the next push is more cautious, never less"
    )


def test_an_old_marker_on_the_hub_never_makes_a_rewritten_file_complete(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    hub = FakeHub()
    reg, store, csv = _machine(tmp_path / "a", hub)
    csv.write_text("first run\n")
    reg.mark_complete(CSV_KEY, {"epochs": 10}, **FIELDS)
    assert store.push(CSV_KEY, **FIELDS).ok
    with reg.atomic(CSV_KEY, **FIELDS) as tmp:  # a rerun writes the same size, then crashes
        tmp.write_text("rerun out\n")
    assert store.push_tracked().ok, "the new file is pushed; the old marker stays on the Hub"
    assert PATH_IN_REPO + ".done" in hub.files(RESULTS.repo_id)
    fresh_reg, fresh, fresh_csv = _machine(tmp_path / "b", hub)
    fetched = fresh.fetch(CSV_KEY, enable=True, **FIELDS)
    assert fetched.ok and fetched.downloaded == [PATH_IN_REPO]
    assert fresh_csv.read_text() == "rerun out\n"
    assert fresh_reg.read_marker(CSV_KEY, **FIELDS) is None, "the old marker was left out"
    assert not fresh_reg.is_complete(CSV_KEY, **FIELDS)
    assert any("does not describe" in message for message in caplog.messages)


def test_a_marker_without_a_sha256_still_arrives_with_its_file(tmp_path: Path) -> None:
    hub = FakeHub()
    hub.put(RESULTS.repo_id, PATH_IN_REPO, b"rows\n")
    hub.put(RESULTS.repo_id, PATH_IN_REPO + ".done", b'{"name": "written by an old version"}\n')
    reg, store, _csv = _machine(tmp_path, hub)
    fetched = store.fetch(CSV_KEY, enable=True, **FIELDS)
    assert fetched.ok and sorted(fetched.downloaded) == [PATH_IN_REPO, PATH_IN_REPO + ".done"]
    assert reg.is_complete(CSV_KEY, **FIELDS)


def test_a_file_deleted_on_the_hub_is_never_pushed_back_unless_forced(tmp_path: Path) -> None:
    hub, _gpu, _gpu_csv, mac, _mac_csv = _two_machines(tmp_path)
    hub.delete(RESULTS.repo_id, PATH_IN_REPO)  # someone removed a bad file in the web UI
    [row] = mac.status(CSV_KEY, **FIELDS)
    assert row.state == REMOTE_DELETED and "deleted on the Hub" in row.note
    report = mac.status_report()
    assert report.to_push() == [] and report.to_push(force=True) == [PATH_IN_REPO]
    assert "Deleted on the Hub" in "\n".join(render_status(report))
    refused = mac.push(CSV_KEY, **FIELDS)
    assert not refused.ok and "--force" in refused.errors[0]
    refused_tracked = mac.push_tracked()
    assert not refused_tracked.ok and refused_tracked.pushed == []
    assert PATH_IN_REPO not in hub.files(RESULTS.repo_id), "nothing was pushed back"
    assert mac.push(CSV_KEY, force=True, **FIELDS).ok
    assert hub.files(RESULTS.repo_id)[PATH_IN_REPO] == b"v1\n"


def _version(text: bytes) -> tuple[RemoteFile, Base]:
    """The Hub's view of ``text`` (LFS-style, with a sha256) and the base recording it."""
    digest = hashlib.sha256(text).hexdigest()
    return RemoteFile(len(text), digest, None), Base(digest, len(text))


@pytest.mark.parametrize(
    ("here", "hub", "base", "want"),
    [
        (b"v1", b"v1", b"v1", IN_SYNC),
        (b"v2", b"v1", b"v1", LOCAL_NEWER),
        (b"v1", b"v2", b"v1", REMOTE_CHANGED),
        (b"v2", b"v3", b"v1", DIVERGED),
        (b"v2", b"v1", None, DIVERGED),
        (b"v1", None, b"v1", REMOTE_DELETED),
        (b"v1", None, None, LOCAL_ONLY),
        (None, b"v1", b"v1", REMOTE_ONLY),
        (None, None, None, MISSING),
    ],
)
def test_the_sync_table(
    tmp_path: Path, here: bytes | None, hub: bytes | None, base: bytes | None, want: str
) -> None:
    local = tmp_path / "f.csv"
    if here is not None:
        local.write_bytes(here)
    remote_file = _version(hub)[0] if hub is not None else None
    recorded = _version(base)[1] if base is not None else None
    row, _digest = status_row(
        "f.csv", local, remote_file, recorded, lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    )
    assert row.state == want
