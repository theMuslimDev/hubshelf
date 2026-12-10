"""The hubshelf command: each command against a store with a fake Hub, and the error paths."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest

from helpers import RESULTS, FakeHub, make
from hubshelf import HubStore
from hubshelf.cli import main
from hubshelf.pointers import Pointer, write_pointer


def _run(argv: list[str], store: HubStore | None = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv, store=store)
    return code, out.getvalue(), err.getvalue()


def _write(root: Path, relative_path: str, text: str = "x") -> Path:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_status_push_and_status_again(root: Path) -> None:
    _reg, store, hub = make(root)
    _write(root, "results/a_seed1.csv", "rows")
    _write(root, "results/notes.txt")
    code, out, _ = _run(["status"], store)
    assert code == 0 and "To push" in out and "results/a_seed1.csv  new here" in out
    assert "Untracked" in out and "results/notes.txt" in out
    code, out, _ = _run(["push", "-m", "first"], store)
    assert code == 0 and "Pushed 1 file(s):" in out and "results/a_seed1.csv" in out
    assert hub.repos[RESULTS.repo_id]["results/a_seed1.csv"] == b"rows"
    assert "results/notes.txt" not in hub.repos[RESULTS.repo_id]
    code, out, _ = _run(["status", str(root / "results")], store)
    assert code == 0 and "Nothing to push. 1 file(s) in sync." in out


def test_push_with_cleanup_leaves_a_pointer_and_fetch_brings_the_file_back(root: Path) -> None:
    _reg, store, _hub = make(root)
    path = _write(root, "results/a_seed1.csv", "rows")
    code, out, _ = _run(["push", "--cleanup"], store)
    assert code == 0 and "Removed 1 local file(s)" in out and not path.exists()
    code, out, _ = _run(["status"], store)
    assert "On the Hub only" in out and "results/a_seed1.csv" in out
    code, out, _ = _run(["fetch", str(path)], store)
    assert code == 0 and "Fetched 1 file(s):" in out and path.read_text() == "rows"


def test_fetch_keeps_the_pointer_version_unless_latest(tmp_path: Path) -> None:
    _reg, store, hub = make(tmp_path)
    path = _write(tmp_path, "results/a_seed1.csv", "v1")
    assert _run(["push", "--cleanup"], store)[0] == 0
    hub.put(RESULTS.repo_id, "results/a_seed1.csv", b"v2")
    assert _run(["fetch", str(path)], store)[0] == 0 and path.read_text() == "v1"
    path.unlink()
    assert _run(["fetch", "--latest", str(path)], store)[0] == 0 and path.read_text() == "v2"


def test_push_refuses_a_hub_change_until_fetch_update_or_force(tmp_path: Path) -> None:
    _reg, store, hub = make(tmp_path)
    path = _write(tmp_path, "results/a_seed1.csv", "v1")
    assert _run(["push"], store)[0] == 0
    hub.put(RESULTS.repo_id, "results/a_seed1.csv", b"v2 from elsewhere")
    code, out, _ = _run(["status"], store)
    assert code == 0 and "Changed on the Hub, not here:" in out
    path.write_text("v3 here")
    code, out, _ = _run(["push"], store)
    assert code == 1 and "Push failed:" in out and "--force" in out
    path.write_text("v1")  # back to the base: only the Hub changed
    code, out, _ = _run(["fetch", "--update"], store)
    assert code == 0 and path.read_text() == "v2 from elsewhere"
    path.write_text("v4 here")
    hub.put(RESULTS.repo_id, "results/a_seed1.csv", b"v5 from elsewhere")
    assert _run(["push"], store)[0] == 1
    assert _run(["push", "--force"], store)[0] == 0
    assert hub.files(RESULTS.repo_id)["results/a_seed1.csv"] == b"v4 here"
    with pytest.raises(SystemExit) as rejected:  # fetch needs a path unless --update
        _run(["fetch"], store)
    assert rejected.value.code == 2


def test_prune_pointers_lists_first_and_removes_only_with_yes(root: Path) -> None:
    _reg, store, hub = make(root)
    hub.put(RESULTS.repo_id, "results/a_seed1.csv", b"kept")
    write_pointer(root / "results/a_seed1.csv", Pointer("results/a_seed1.csv", "a" * 64, 4))
    gone = root / "results" / "a_seed2.csv"
    write_pointer(gone, Pointer("results/a_seed2.csv", "b" * 64, 4))
    code, out, _ = _run(["prune-pointers"], store)
    assert code == 0 and "1 stale pointer(s)" in out and "a_seed2.csv.hfref" in out
    assert (root / "results/a_seed2.csv.hfref").exists()
    code, out, _ = _run(["prune-pointers", "--yes"], store)
    assert code == 0 and "Removed 1 stale pointer(s)" in out
    assert not (root / "results/a_seed2.csv.hfref").exists()
    assert (root / "results/a_seed1.csv.hfref").exists()


def test_a_failed_push_exits_1_and_points_at_the_doctor(root: Path) -> None:
    _reg, store, _hub = make(root, hub=FakeHub(fail=ConnectionError("offline")))
    _write(root, "results/a_seed1.csv")
    code, out, err = _run(["push"], store)
    assert code == 1 and "Push failed:" in out and "hubshelf doctor" in err


def test_status_with_an_unreachable_hub_exits_1_and_points_at_the_doctor(tmp_path: Path) -> None:
    _reg, store, _hub = make(tmp_path, hub=FakeHub(fail=ConnectionError("offline")))
    _write(tmp_path, "results/a_seed1.csv")
    code, out, err = _run(["status"], store)
    assert code == 1 and "results/a_seed1.csv" in out and "hubshelf doctor" in err


def test_a_path_outside_the_root_and_bad_arguments_exit_2(root: Path) -> None:
    _reg, store, _hub = make(root)
    code, _out, err = _run(["status", "/"], store)
    assert code == 2 and "outside the root" in err
    for argv in (["status", "--bogus"], ["fetch"], ["nope"]):
        with pytest.raises(SystemExit) as rejected:
            _run(argv, store)
        assert rejected.value.code == 2, argv


def test_a_missing_config_exits_2_and_points_at_the_doctor(root: Path) -> None:
    code, out, err = _run(["--config", str(root / "missing.toml"), "status"])
    assert code == 2 and out == ""
    assert "missing.toml" in err and 'Run "hubshelf doctor"' in err


CONFIG = """
root = "artifacts"
[keys]
"results.sweep" = "results/sweep_seed{seed}.csv"
[repos.results]
repo_id = "your-user/your-results"
type = "dataset"
"""


def test_doctor_runs_offline_and_reports_the_config(root: Path) -> None:
    config = _write(root, "hubshelf.toml", CONFIG)
    code, out, _ = _run(["--config", str(config), "doctor"])
    assert code in (0, 1) and out.startswith("hubshelf doctor (read-only)")
    for name in ("python", "huggingface_hub", "config", "token your-user/your-results"):
        assert f"] {name} " in out, name
    assert "] repo " not in out, "no network without --online"
    code, out, _ = _run(["--config", str(root / "none.toml"), "doctor"])
    config_line = next(line for line in out.splitlines() if "] config " in line)
    assert code == 1 and "none.toml" in config_line
    _reg, store, _hub = make(root)
    code, out, _ = _run(["--config", str(config), "doctor", "--online"], store)
    assert "] repo your-user/your-results" in out and "reachable, private" in out


def test_verify_and_cleanup_free_disk_only_for_files_equal_on_the_hub(root: Path) -> None:
    _reg, store, hub = make(root)
    same = _write(root, "results/a_seed1.csv", "pushed")
    changed = _write(root, "results/a_seed2.csv", "pushed too")
    assert _run(["push"], store)[0] == 0
    changed.write_text("edited after the push")
    code, out, _ = _run(["verify"], store)
    assert code == 1 and "1 file(s) equal to their Hub copy." in out
    assert "results/a_seed2.csv: size or sha256 differs from the Hub" in out
    code, out, _ = _run(["cleanup", str(root / "results")], store)
    assert code == 1 and "Removed 1 local file(s)" in out and "Kept" in out
    assert not same.exists() and (root / "results" / "a_seed1.csv.hfref").exists()
    assert changed.read_text() == "edited after the push", "a file that differs is never removed"
    assert hub.files(RESULTS.repo_id)["results/a_seed2.csv"] == b"pushed too"
    code, out, _ = _run(["verify", str(changed)], store)
    assert code == 1 and "a_seed1" not in out


def test_status_remote_shows_what_a_fresh_machine_can_fetch(root: Path) -> None:
    _reg, store, hub = make(root)
    hub.put(RESULTS.repo_id, "results/x_seed1.csv", b"pushed by the other machine")
    hub.put(RESULTS.repo_id, "results/notes.txt", b"matches no key")
    code, out, _ = _run(["status"], store)
    assert code == 0 and "results/x_seed1.csv" not in out, "local view by default"
    code, out, _ = _run(["status", "--remote"], store)
    assert code == 0 and "On the Hub only:" in out and "results/x_seed1.csv" in out
    assert "notes.txt" not in out, "untracked Hub files are not offered"
    target = root / "results" / "x_seed1.csv"
    assert _run(["fetch", str(target)], store)[0] == 0
    assert target.read_bytes() == b"pushed by the other machine"
    _reg2, offline, _ = make(root / "other", hub=FakeHub(fail=ConnectionError("offline")))
    code, out, _ = _run(["status", "--remote"], offline)
    assert code == 1 and "could not list the repo" in out


def test_fetch_path_brings_the_marker_and_arrives_complete(tmp_path: Path) -> None:
    reg, store, hub = make(tmp_path / "gpu")
    _write(reg.root, "results/a_seed1.csv", "rows")
    reg.mark_complete("results.csv", name="a", seed=1)
    assert _run(["push"], store)[0] == 0
    assert "results/a_seed1.csv.done" in hub.files(RESULTS.repo_id)
    fresh_reg, fresh, _ = make(tmp_path / "laptop", hub=hub)
    target = fresh_reg.root / "results" / "a_seed1.csv"
    code, out, _ = _run(["fetch", str(target)], fresh)
    assert code == 0 and "results/a_seed1.csv.done" in out
    assert fresh_reg.is_complete("results.csv", name="a", seed=1)


def test_fetch_refuses_an_untracked_path(root: Path) -> None:
    _reg, store, hub = make(root)
    hub.put(RESULTS.repo_id, "results/notes.txt", b"matches no key")
    code, out, _ = _run(["fetch", str(root / "results" / "notes.txt")], store)
    assert code == 1 and "not tracked" in out and "results/notes.txt" in out
    assert not (root / "results" / "notes.txt").exists()


def test_fetch_a_folder_brings_its_tracked_files(root: Path) -> None:
    _reg, store, hub = make(root)
    hub.put(RESULTS.repo_id, "results/a_seed1.csv", b"a")
    hub.put(RESULTS.repo_id, "results/b_seed2.csv", b"b")
    hub.put(RESULTS.repo_id, "results/notes.txt", b"matches no key")
    code, out, _ = _run(["fetch", str(root / "results")], store)
    assert code == 0 and "Fetched 2 file(s):" in out
    assert (root / "results" / "a_seed1.csv").read_bytes() == b"a"
    assert (root / "results" / "b_seed2.csv").read_bytes() == b"b"
    assert not (root / "results" / "notes.txt").exists()


def test_fetch_update_skips_a_file_with_no_repo_and_still_updates_the_rest(tmp_path: Path) -> None:
    reg, store, hub = make(tmp_path)
    csv = _write(reg.root, "results/a_seed1.csv", "v1")
    assert _run(["push"], store)[0] == 0
    hub.put(RESULTS.repo_id, "results/a_seed1.csv", b"v2 from the other machine")
    _write(reg.root, "misc/plain.txt", "no repo serves misc/")
    code, out, _ = _run(["fetch", "--update"], store)
    assert code == 1 and "ConnectionError" not in out
    assert "misc/plain.txt" in out and "no Hub repo is configured" in out
    assert "results/a_seed1.csv" in out and csv.read_text() == "v2 from the other machine"
