"""Completion markers: write, read, clear, and the size and sha256 that tie a marker to its file."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from helpers import TEMPLATES, make
from hubshelf import Registry, markers
from hubshelf.markers import marker_path
from hubshelf.pointers import Pointer, write_pointer


def test_marker_lifecycle(root: Path) -> None:
    f = root / "a" / "out.csv"
    f.parent.mkdir()
    f.write_text("x,y\n")
    assert not markers.is_complete(f) and markers.read_marker(f) is None
    assert not markers.clear_marker(f)
    written = markers.mark_complete(f, epochs=7, stop_reason="max_epochs")
    assert written == marker_path(f) == root / "a" / "out.csv.done"
    record = markers.read_marker(f)
    assert (
        record
        and record["epochs"] == 7
        and record["name"] == "out.csv"
        and "finished_utc" in record
    )
    assert record["size"] == 4 and record["sha256"] == hashlib.sha256(b"x,y\n").hexdigest()
    assert "git_commit" not in record, "git is opt-in"
    assert markers.is_complete(f)
    assert markers.clear_marker(f) and not markers.is_complete(f)
    assert not list(root.rglob("*.tmp"))


def test_marking_a_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        markers.mark_complete(tmp_path / "never_written.csv")
    assert not marker_path(tmp_path / "never_written.csv").exists()


def test_a_rewrite_after_marking_is_not_complete(tmp_path: Path) -> None:
    f = tmp_path / "out.csv"
    f.write_text("old\n")
    markers.mark_complete(f)
    assert markers.is_complete(f) and markers.is_complete(f, check_hash=True)
    f.write_text("new rows\n")  # a rerun wrote different output and has not marked it yet
    assert not markers.is_complete(f)


def test_a_same_size_rewrite_is_caught_by_the_hash_check(tmp_path: Path) -> None:
    f = tmp_path / "out.csv"
    f.write_text("aa\n")
    markers.mark_complete(f)
    f.write_text("bb\n")
    assert markers.is_complete(f), "the default check compares the size only"
    assert not markers.is_complete(f, check_hash=True)


def test_a_cleaned_up_file_is_complete_through_its_pointer(tmp_path: Path) -> None:
    f = tmp_path / "w.bin"
    f.write_bytes(b"weights")
    markers.mark_complete(f)
    digest = hashlib.sha256(b"weights").hexdigest()
    f.unlink()
    assert not markers.is_complete(f), "no file and no pointer: nothing is left"
    write_pointer(f, Pointer("w.bin", digest, 7))
    assert markers.is_complete(f)
    write_pointer(f, Pointer("w.bin", "0" * 64, 7))  # the Hub copy is a different file
    assert not markers.is_complete(f)


def test_an_unreadable_marker_is_not_complete(tmp_path: Path) -> None:
    f = tmp_path / "w.bin"
    f.write_bytes(b"x")
    marker_path(f).write_text("{not json")
    assert markers.read_marker(f) is None and not markers.is_complete(f)
    marker_path(f).write_text("[1, 2]")
    assert markers.read_marker(f) is None and not markers.is_complete(f)


def test_a_marker_without_size_and_sha256_counts_by_existence(tmp_path: Path) -> None:
    f = tmp_path / "w.bin"
    marker_path(f).write_text('{"name": "w.bin", "finished_utc": "2026-01-01T00:00:00+00:00"}')
    assert markers.is_complete(f), "a marker written before size and sha256 were recorded"


def test_git_dir_outside_a_repo_gives_null(root: Path) -> None:
    f = root / "w.bin"
    f.write_bytes(b"x")
    markers.mark_complete(f, git_dir=root)
    record = markers.read_marker(f)
    assert record is not None and record["git_commit"] is None


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_dir_inside_a_repo_records_the_head_commit(root: Path) -> None:
    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "start")
    f = root / "w.bin"
    f.write_bytes(b"x")
    markers.mark_complete(f, git_dir=root)
    record = markers.read_marker(f)
    assert record is not None and record["git_commit"] == git("rev-parse", "HEAD")
    assert re.fullmatch(r"[0-9a-f]{40}", record["git_commit"])


def test_registry_level_markers(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    f = reg.resolve("results.csv", name="sweep", seed=2)
    f.parent.mkdir(parents=True)
    f.write_text("rows\n")
    reg.mark_complete("results.csv", {"rows": 4}, name="sweep", seed=2)
    record = reg.read_marker("results.csv", name="sweep", seed=2)
    assert record and record["rows"] == 4 and record["fields"] == {"name": "sweep", "seed": 2}
    assert reg.is_complete("results.csv", name="sweep", seed=2)
    assert reg.is_complete("results.csv", check_hash=True, name="sweep", seed=2)
    assert not reg.is_complete("results.csv", name="sweep", seed=3)
    assert reg.clear_marker("results.csv", name="sweep", seed=2)


def test_info_may_use_any_field_name(tmp_path: Path) -> None:
    reg = Registry(TEMPLATES, tmp_path)
    with reg.atomic("plain") as tmp:
        tmp.write_text("rows\n")
    info = {"name": "run7", "path": "elsewhere", "git_dir": "not a folder"}
    reg.mark_complete("plain", info)
    record = reg.read_marker("plain")
    assert record is not None and {k: record[k] for k in info} == info
    assert "git_commit" not in record, "git_dir in info is a field, not the git folder"
    assert reg.is_complete("plain", check_hash=True)


def test_an_atomic_write_of_a_key_clears_its_marker(tmp_path: Path) -> None:
    reg = Registry(TEMPLATES, tmp_path)
    with reg.atomic("plain") as tmp:
        tmp.write_text("first run\n")
    reg.mark_complete("plain")
    with pytest.raises(RuntimeError), reg.atomic("plain") as tmp:
        tmp.write_text("second run, half")
        raise RuntimeError("the rerun crashed")
    assert not reg.read_marker("plain"), "a crashed rerun leaves no marker"
    assert not reg.is_complete("plain")


def test_cleanup_never_removes_the_marker_and_is_complete_stays_true(root: Path) -> None:
    reg, store, _hub = make(root)
    reg.resolve("results.csv", name="a", seed=1).parent.mkdir(parents=True)
    reg.resolve("results.csv", name="a", seed=1).write_text("x,y\n1,2\n")
    reg.mark_complete("results.csv", name="a", seed=1)
    res = store.push("results.csv", cleanup=True, name="a", seed=1)
    assert res.ok and res.cleaned
    assert not reg.resolve("results.csv", name="a", seed=1).exists()
    assert reg.is_complete("results.csv", name="a", seed=1)
