"""Command line text: status, push, fetch and prune output as plain lines."""

from __future__ import annotations

from hubshelf import cli
from hubshelf.results import (
    IN_SYNC,
    LOCAL_NEWER,
    LOCAL_ONLY,
    REMOTE_ONLY,
    UNKNOWN,
    FetchResult,
    FileStatus,
    PointerPruneResult,
    PushResult,
    StatusReport,
)


def test_status_lists_what_to_push_strays_pointers_and_stale_pointers() -> None:
    rows = [
        FileStatus("results/a.csv", IN_SYNC),
        FileStatus("results/b.csv", LOCAL_ONLY),
        FileStatus("results/c.csv", LOCAL_NEWER),
        FileStatus("results/d.csv", REMOTE_ONLY),
        FileStatus("misc/e.txt", UNKNOWN, note="no Hub repo is configured for this path"),
    ]
    text = "\n".join(
        cli.render_status(
            StatusReport(rows, ["results/notes.txt"], ["results/old.csv.hfref"]),
        )
    )
    assert "To push (new or changed here):" in text
    assert "results/b.csv  new here" in text and "results/c.csv  differs" in text
    assert "On the Hub only:" in text and "results/d.csv" in text
    assert "Untracked (match no key, never uploaded):" in text and "results/notes.txt" in text
    assert "Stale pointers" in text and "results/old.csv.hfref" in text
    assert "Could not be checked:" in text and "misc/e.txt  no Hub repo" in text
    assert "1 file(s) in sync." in text and "Nothing to push" not in text


def test_status_says_so_when_everything_is_in_sync_or_empty() -> None:
    synced = StatusReport([FileStatus("a", IN_SYNC), FileStatus("b", IN_SYNC)])
    assert cli.render_status(synced) == ["Nothing to push. 2 file(s) in sync."]
    assert cli.render_status(StatusReport()) == ["Nothing to push."]


def test_push_text_covers_success_nothing_cleanup_and_failure() -> None:
    assert cli.render_push(PushResult(ok=True)) == ["Nothing to push."]
    done = cli.render_push(PushResult(ok=True, pushed=["a.csv"], cleaned=["a.csv"]))
    assert done[0] == "Pushed 1 file(s):" and "Removed 1 local file(s)" in done[2]
    failed = cli.render_push(PushResult(ok=False, pushed=["a.csv"], errors=["boom"]))
    assert failed[0] == "Push failed:" and "    boom" in failed
    assert "Uploaded before the failure (1 file(s)):" in failed


def test_fetch_and_prune_text() -> None:
    assert cli.render_fetch(FetchResult(None, False, error="offline")) == [
        "Fetch failed:",
        "    offline",
    ]
    assert cli.render_fetch(FetchResult(None, True)) == [
        "Nothing to fetch: the files are already here."
    ]
    got = cli.render_fetch(FetchResult(None, True, downloaded=["a.csv"]))
    assert got == ["Fetched 1 file(s):", "    a.csv"]
    assert cli.render_prune(PointerPruneResult(ok=True), dry_run=True) == ["No stale pointers."]
    dry = cli.render_prune(PointerPruneResult(ok=True, stale=["x.hfref"]), dry_run=True)
    assert "1 stale pointer(s)" in dry[0] and "--yes" in dry[-1]
    done = cli.render_prune(
        PointerPruneResult(ok=True, stale=["x.hfref"], removed=["x.hfref"]), dry_run=False
    )
    assert done[0] == "Removed 1 stale pointer(s):"
    bad = cli.render_prune(PointerPruneResult(ok=False, errors=["offline"]), dry_run=False)
    assert bad[0] == "Nothing removed:"
