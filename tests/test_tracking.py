"""Tracked files: patterns, markers and sidecars, the walk, status_report and push_tracked."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from helpers import RESULTS, FakeHub, make
from hubshelf import Entry, HubStore, Registry
from hubshelf.pointers import Pointer, write_pointer
from hubshelf.results import IN_SYNC, LOCAL_NEWER, LOCAL_ONLY, REMOTE_ONLY

WEIGHTS = Entry(
    "models/{run}_best_s{seed}.safetensors", sidecars=(".json",), patterns=(("seed", "[0-9]+"),)
)


def _touch(root: Path, relative_path: str, text: str = "x") -> Path:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_a_key_tracks_its_file_its_sidecar_and_its_marker_only(root: Path) -> None:
    reg = Registry({"w": WEIGHTS}, root)
    tracked = [
        "models/run_best_s42.safetensors",
        "models/run_best_s42.json",
        "models/run_best_s42.safetensors.done",
    ]
    strays = [
        "models/run_best_s42.safetensors.bak",
        "models/run_best_s42 (copy).safetensors",
        "models/run_best_sx.safetensors",  # the seed pattern is digits
        "models/sub/run_best_s1.safetensors",  # a field never spans a folder
        "models/run_best_s42.json.done",  # markers hang off the main file only
        "models/run_best_s42.safetensors.hfref",
    ]
    assert all(reg.is_tracked(p) for p in tracked)
    assert not any(reg.is_tracked(p) for p in strays)


def test_a_repeated_placeholder_must_match_the_same_text_and_marker_can_be_off(root: Path) -> None:
    reg = Registry({"twice": "{n}/{n}.bin", "quiet": Entry("q/{n}.bin", marker=False)}, root)
    assert reg.is_tracked("a/a.bin") and not reg.is_tracked("a/b.bin")
    assert reg.is_tracked("q/x.bin") and not reg.is_tracked("q/x.bin.done")
    assert reg.marker_files("quiet", n="x") == []
    assert reg.marker_files("twice", n="a") == [root / "a" / "a.bin.done"]


def test_a_bad_pattern_is_rejected_with_the_key(root: Path) -> None:
    for patterns, mentions in [
        ((("seed", "[0-9"),), "not a regular expression"),
        ((("nope", "x"),), "no such field"),
    ]:
        with pytest.raises(ValueError) as caught:
            Registry({"w": Entry("a/{seed}.bin", patterns=patterns)}, root)
        assert "key 'w'" in str(caught.value) and mentions in str(caught.value)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need extra rights on Windows")
def test_the_walk_skips_symlinks_hidden_files_temp_files_and_pointers(root: Path) -> None:
    reg = Registry({"csv": "results/{name}.csv"}, root)
    _touch(root, "results/a.csv")
    _touch(root, "results/notes.txt")
    _touch(root, "results/.hidden.csv")
    _touch(root, "results/.scratch/b.csv")
    _touch(root, "results/c.csv.tmp")
    _touch(root, "results/d.csv.hfref")
    (root / "results" / "link.csv").symlink_to(root / "results" / "a.csv")
    (root / "linked").symlink_to(root / "results")
    assert reg.tracked_files() == ["results/a.csv"]
    assert reg.untracked_files() == ["results/notes.txt"]


def _report_setup(root: Path) -> tuple[Registry, HubStore, FakeHub]:
    reg, store, hub = make(root)
    repo = RESULTS.repo_id
    hub.put(repo, "results/a_seed1.csv", b"same")
    hub.put(repo, "results/a_seed3.csv", b"old")
    hub.put(repo, "results/a_seed4.csv", b"kept on the hub")
    _touch(root, "results/a_seed1.csv", "same")  # in sync
    _touch(root, "results/a_seed2.csv", "new")  # only here
    _touch(root, "results/a_seed3.csv", "old")
    assert store.verify("results.csv", name="a", seed=3).ok  # this machine has seen "old": its base
    _touch(root, "results/a_seed3.csv", "changed")  # then changed here only
    pointer_target = root / "results" / "a_seed4.csv"
    write_pointer(pointer_target, Pointer("results/a_seed4.csv", "a" * 64, 15))  # on the Hub only
    gone = root / "results" / "a_seed5.csv"
    write_pointer(gone, Pointer("results/a_seed5.csv", "b" * 64, 3))  # gone from the Hub
    _touch(root, "results/notes.txt")  # a stray under a routed folder
    _touch(root, "scratch/other.txt")  # not under any route: not reported at all
    return reg, store, hub


def test_status_report_works_like_git_status(root: Path) -> None:
    _reg, store, _hub = _report_setup(root)
    report = store.status_report()
    states = {r.relative_path: r.state for r in report.rows}
    assert states == {
        "results/a_seed1.csv": IN_SYNC,
        "results/a_seed2.csv": LOCAL_ONLY,
        "results/a_seed3.csv": LOCAL_NEWER,
        "results/a_seed4.csv": REMOTE_ONLY,
    }
    assert report.untracked == ["results/notes.txt"]
    assert report.stale_pointers == ["results/a_seed5.csv.hfref"]
    assert report.to_push() == ["results/a_seed2.csv", "results/a_seed3.csv"]
    only = store.status_report([root / "results" / "a_seed2.csv"])
    assert [r.relative_path for r in only.rows] == ["results/a_seed2.csv"]
    assert only.untracked == [] and only.stale_pointers == []


def test_push_tracked_uploads_only_what_changed_and_never_strays(root: Path) -> None:
    _reg, store, hub = _report_setup(root)
    result = store.push_tracked()
    assert result.ok and sorted(result.pushed) == ["results/a_seed2.csv", "results/a_seed3.csv"]
    stored = hub.repos[RESULTS.repo_id]
    assert stored["results/a_seed2.csv"] == b"new" and stored["results/a_seed3.csv"] == b"changed"
    assert "results/notes.txt" not in stored and "scratch/other.txt" not in stored
    again = store.push_tracked()
    assert again.ok and again.pushed == [], "nothing left to push"


def test_push_tracked_stops_when_a_state_is_unknown(root: Path) -> None:
    _reg, store, hub = make(root)
    _touch(root, "misc/plain.txt")  # tracked by the 'plain' key but under no route
    result = store.push_tracked()
    assert not result.ok and "no Hub repo" in result.errors[0]
    assert hub.calls == [], "nothing was contacted for an unrouted file"
    _reg2, store2, hub2 = make(root, hub=FakeHub(fail=ConnectionError("offline")))
    (root / "misc" / "plain.txt").unlink()
    _touch(root, "results/a_seed2.csv")
    result2 = store2.push_tracked()
    assert not result2.ok and "Hub not reachable" in result2.errors[0]
    assert "commit" not in " ".join(hub2.calls)


def test_the_marker_travels_with_the_file_and_arrives_complete(root: Path) -> None:
    reg, store, hub = make(root)
    _touch(root, "results/a_seed1.csv", "rows")
    reg.mark_complete("results.csv", name="a", seed=1)
    assert store.push("results.csv", name="a", seed=1).ok
    stored = hub.repos[RESULTS.repo_id]
    assert "results/a_seed1.csv.done" in stored, "the marker was pushed with the file"
    (root / "results" / "a_seed1.csv").unlink()
    (root / "results" / "a_seed1.csv.done").unlink()
    fetched = store.fetch("results.csv", enable=True, name="a", seed=1)
    assert fetched.ok and sorted(fetched.downloaded) == [
        "results/a_seed1.csv",
        "results/a_seed1.csv.done",
    ]
    assert reg.is_complete("results.csv", name="a", seed=1)


def test_a_key_without_a_marker_on_the_hub_still_fetches(root: Path) -> None:
    reg, store, hub = make(root)
    hub.put(RESULTS.repo_id, "results/a_seed1.csv", b"rows")
    fetched = store.fetch("results.csv", enable=True, name="a", seed=1)
    assert fetched.ok and fetched.downloaded == ["results/a_seed1.csv"]
    assert not reg.is_complete("results.csv", name="a", seed=1)
