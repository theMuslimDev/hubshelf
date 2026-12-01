"""Atomic writes, cleanup_scope and run_main, in process (no signals)."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest

from hubshelf import atomic, interrupt
from hubshelf.atomic import atomic_path, write_bytes_atomic, write_text_atomic


def test_success_replaces_and_leaves_no_tmp(root: Path) -> None:
    target = root / "sub" / "out.json"
    write_text_atomic(target, "one")
    write_bytes_atomic(target, b"two")
    assert target.read_bytes() == b"two"
    assert [p.name for p in target.parent.iterdir()] == ["out.json"]


def test_failure_or_interrupt_leaves_old_file_and_no_tmp(root: Path) -> None:
    target = root / "out.json"
    write_text_atomic(target, "one")
    for exc in (KeyboardInterrupt, RuntimeError):
        with pytest.raises(exc), atomic_path(target) as tmp:
            tmp.write_text("half")
            raise exc
        assert target.read_text() == "one"
        assert [p.name for p in root.iterdir()] == ["out.json"], list(root.iterdir())


def test_two_writers_of_one_target_never_share_a_temp_file(root: Path) -> None:
    target = root / "state.json"
    with atomic_path(target) as first, atomic_path(target) as second:
        assert first != second and first.parent == second.parent == root
        first.write_text("first")
        second.write_text("second")
    assert target.read_text() == "first", "the outer writer finished last"
    assert [p.name for p in root.iterdir()] == ["state.json"]


def test_the_temp_file_reaches_the_disk_before_the_rename(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = root / "out.json"
    write_text_atomic(target, "old")
    synced: list[tuple[str, str]] = []

    def record(path: Path) -> None:
        synced.append((path.read_text(), target.read_text()))

    monkeypatch.setattr(atomic, "_sync_file", record)
    write_text_atomic(target, "new")
    assert synced == [("new", "old")], "synced while the target still held the old content"


def test_an_atomic_write_keeps_the_usual_file_mode(root: Path) -> None:
    plain = root / "plain.txt"
    plain.write_text("x")
    written = root / "written.txt"
    write_text_atomic(written, "x")
    assert written.stat().st_mode == plain.stat().st_mode


def test_scope_cleans_on_every_exit() -> None:
    hits: list[int] = []
    with interrupt.cleanup_scope(lambda: hits.append(1)):
        pass
    for exc in (ValueError, KeyboardInterrupt):
        with pytest.raises(exc), interrupt.cleanup_scope(lambda: hits.append(1)):
            raise exc
    assert len(hits) == 3


def test_run_main_maps_ctrl_c_to_130_and_lets_other_errors_through() -> None:
    def ctrl_c() -> int:
        raise KeyboardInterrupt

    def broken() -> int:
        raise RuntimeError("boom")

    assert interrupt.run_main(lambda: None) == 0 and interrupt.run_main(lambda: 3) == 3
    with contextlib.redirect_stderr(io.StringIO()):
        assert interrupt.run_main(ctrl_c) == 130
    with pytest.raises(RuntimeError):
        interrupt.run_main(broken)
