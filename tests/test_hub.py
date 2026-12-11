"""HubStore with a fake HfApi and a fake download function: no network, no real token."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from helpers import (
    MODELS,
    PROJECT_TOKEN,
    RESULTS,
    ROUTES,
    TEMPLATES,
    TOKEN_SETTINGS,
    FakeHTTPError,
    FakeHub,
    bomb,
    make,
    write_project,
)
from hubshelf import HubStore, Registry, hashing
from hubshelf.cli import render_fetch
from hubshelf.pointers import POINTER_SUFFIX, Pointer, pointer_path, read_pointer, write_pointer
from hubshelf.results import (
    IN_SYNC,
    LOCAL_NEWER,
    LOCAL_ONLY,
    MISSING,
    REMOTE_ONLY,
    UNKNOWN,
    HubError,
    PointerPruneResult,
)

BLOB = b"w" * 5000
WEIGHTS = "models/m1/best.safetensors"
SIDECAR = "models/m1/best.json"
CSV = "results/sweep_seed1.csv"


def _seed_local(reg: Registry) -> None:
    main, side = reg.files("model.best", name="m1")
    main.parent.mkdir(parents=True, exist_ok=True)
    main.write_bytes(BLOB)
    side.write_text('{"a": 1}\n')


def _seed_hub(hub: FakeHub) -> None:
    hub.put(MODELS.repo_id, "m1/best.safetensors", BLOB)
    hub.put(MODELS.repo_id, "m1/best.json", b'{"a": 1}\n')


def test_network_is_off_by_default(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    store = HubStore(reg, ROUTES, api=bomb, download=bomb)  # creating a store calls nothing
    res = store.fetch("model.best", name="m1")
    assert not res.ok and res.error and "fetch is off" in res.error and not res.downloaded
    on = HubStore(reg, ROUTES, api=bomb, download=bomb, enable_fetch=True)
    assert not on.fetch("model.best", enable=False, name="m1").ok, "per call wins"


def test_fetch_of_present_files_contacts_nothing(root: Path) -> None:
    reg, store, hub = make(root)
    _seed_local(reg)
    res = store.fetch("model.best", enable=True, name="m1")
    assert res.ok and not res.downloaded and hub.calls == []


def test_fetch_downloads_verifies_and_returns_input_record(root: Path) -> None:
    reg, store, hub = make(root)
    _seed_hub(hub)
    res = store.fetch("model.best", enable=True, name="m1")
    assert res.ok and res.path == reg.resolve("model.best", name="m1")
    assert sorted(res.downloaded) == [SIDECAR, WEIGHTS]
    assert res.revisions == {WEIGHTS: hub.sha, SIDECAR: hub.sha}
    assert reg.exists("model.best", name="m1")
    record = res.input_record()
    assert record[WEIGHTS] == {"sha256": hashlib.sha256(BLOB).hexdigest(), "revision": hub.sha}
    assert record[SIDECAR]["sha256"] == hashlib.sha256(b'{"a": 1}\n').hexdigest()
    assert not [p for p in root.rglob("*") if p.name.startswith(".hubshelf-")], (
        "scratch folder removed"
    )


def test_sha256_verify_rejects_a_corrupted_download(root: Path) -> None:
    reg, store, hub = make(root)
    _seed_hub(hub)
    hub.corrupt = True
    res = store.fetch("model.best", enable=True, name="m1")
    assert not res.ok and res.error and "does not match" in res.error
    assert not reg.resolve("model.best", name="m1").exists(), "a bad download leaves no file"
    assert not list(root.rglob("*.safetensors"))
    assert not [p for p in root.rglob("*") if p.name.startswith(".hubshelf-")]


def test_fetch_of_a_file_not_on_the_hub_fails_softly(root: Path) -> None:
    _reg, store, _hub = make(root)
    res = store.fetch("model.best", enable=True, name="m1")
    assert not res.ok and res.error and "not in" in res.error


def test_a_fetch_that_fails_partway_keeps_what_it_already_replaced(root: Path) -> None:
    reg, store, hub = make(root)
    hub.put(RESULTS.repo_id, "results/a_seed1.csv", b"a")
    hub.put(RESULTS.repo_id, "results/b_seed1.csv", b"b")
    calls: list[str] = []

    def flaky(repo_id: str, repo_type: str, path: str, revision: str | None, d: Path) -> Path:
        calls.append(path)
        if len(calls) == 2:
            raise ConnectionError("dropped")
        return hub.download(repo_id, repo_type, path, revision, d)

    store = HubStore(reg, ROUTES, api=hub, download=flaky)
    paths = [root / "results/a_seed1.csv", root / "results/b_seed1.csv"]
    result = store.fetch_paths(paths, enable=True)
    assert not result.ok and result.error and "dropped" in result.error
    assert result.downloaded == ["results/a_seed1.csv"] and (root / "results/a_seed1.csv").exists()
    text = "\n".join(render_fetch(result))
    assert "Fetch failed" in text and "results/a_seed1.csv" in text


def test_fetch_removes_the_pointer_and_enable_fetch_on_the_store(root: Path) -> None:
    reg, store, hub = make(root, enable_fetch=True)
    _seed_hub(hub)
    _seed_local(reg)
    assert store.push("model.best", cleanup=True, name="m1").ok
    main = reg.resolve("model.best", name="m1")
    assert pointer_path(main).is_file() and reg.state("model.best", name="m1") == "pointer"
    res = store.fetch("model.best", name="m1")  # the store-level switch, no per-call flag
    assert res.ok and main.is_file() and not pointer_path(main).exists()
    assert not store.fetch("model.best", enable=False, name="m1").error  # present: nothing to do


def test_nothing_raises_on_network_errors(root: Path) -> None:
    reg, store, hub = make(root, hub=FakeHub(fail=ConnectionError("offline")))
    _seed_local(reg)
    assert not store.fetch("results.csv", enable=True, name="sweep", seed=1).ok
    assert not store.push("model.best", name="m1").ok
    res = store.verify("model.best", name="m1")
    assert not res.ok and "ConnectionError" in res.errors[0]
    assert [s.state for s in store.status("model.best", name="m1")] == [UNKNOWN, UNKNOWN]
    probe = store.probe()
    assert [p.error for p in probe] == ["ConnectionError", "ConnectionError"]
    assert hub.calls, "the fake was reached and failed"


def test_raise_for_error_raises_on_failure_and_returns_the_result_on_success(
    tmp_path: Path,
) -> None:
    reg, store, _hub = make(tmp_path)
    _seed_local(reg)
    pushed = store.push("model.best", name="m1")
    assert pushed.ok and pushed.raise_for_error() is pushed
    with pytest.raises(HubError, match="fetch is off"):
        store.fetch("results.csv", enable=False, name="sweep", seed=1).raise_for_error()
    _reg, offline, _ = make(tmp_path, hub=FakeHub(fail=ConnectionError("offline")))
    with pytest.raises(HubError, match="ConnectionError"):
        offline.verify("model.best", name="m1").raise_for_error()
    with pytest.raises(HubError, match="unreadable pointer"):
        PointerPruneResult(ok=False, errors=["a.hfref: unreadable pointer"]).raise_for_error()


def test_push_uploads_verifies_and_is_idempotent(root: Path) -> None:
    reg, store, hub = make(root)
    _seed_local(reg)
    res = store.push("model.best", message="add m1", name="m1")
    assert res.ok and sorted(res.pushed) == [SIDECAR, WEIGHTS]
    assert res.verified[WEIGHTS] == hashlib.sha256(BLOB).hexdigest()
    assert hub.repos[MODELS.repo_id]["m1/best.safetensors"] == BLOB
    before = list(hub.calls)
    again = store.push("model.best", name="m1")
    assert (
        again.ok
        and again.pushed == []
        and hub.calls.count("create_commit") == before.count("create_commit")
    )


def test_push_refuses_a_public_repo_unless_allowed(root: Path) -> None:
    reg, store, hub = make(root, hub=FakeHub(private=False))
    _seed_local(reg)
    res = store.push("model.best", name="m1")
    assert not res.ok and "not private" in res.errors[0] and "create_commit" not in hub.calls
    reg2, store2, hub2 = make(root, hub=FakeHub(private=False), allow_public=True)
    assert store2.push("model.best", name="m1").ok and reg2.exists("model.best", name="m1")
    assert "create_commit" in hub2.calls


def test_push_retries_a_failed_commit(root: Path) -> None:
    hub = FakeHub()
    hub.commit_errors = [TimeoutError("slow"), TimeoutError("slow")]
    reg, store, hub = make(root, hub=hub, retry_wait=0)
    _seed_local(reg)
    res = store.push("model.best", name="m1")
    assert res.ok and sorted(res.pushed) == [SIDECAR, WEIGHTS]
    assert hub.calls.count("create_commit") == 3


class TransportError(Exception):  # noqa: N818 - named like httpx's, which is not an OSError
    """Shaped like ``httpx``'s transport errors: a plain ``Exception``, not an ``OSError``."""


class ReadTimeout(TransportError):  # noqa: N818 - named like httpx's
    pass


@pytest.mark.parametrize(
    "error",
    [
        FakeHTTPError(401),
        FakeHTTPError(404),
        ValueError("bug"),
        FileNotFoundError("a local file vanished"),
        PermissionError("a local file is not readable"),
    ],
)
def test_push_does_not_retry_auth_not_found_or_other_errors(
    tmp_path: Path, error: Exception
) -> None:
    hub = FakeHub()
    hub.commit_errors = [error]
    reg, store, hub = make(tmp_path, hub=hub, retry_wait=0)
    _seed_local(reg)
    assert not store.push("model.best", name="m1").ok
    assert hub.calls.count("create_commit") == 1


@pytest.mark.parametrize(
    "error", [ReadTimeout("read timed out"), ConnectionResetError("reset"), TimeoutError("slow")]
)
def test_push_retries_network_errors_of_any_library(tmp_path: Path, error: Exception) -> None:
    hub = FakeHub()
    hub.commit_errors = [error, error]
    reg, store, hub = make(tmp_path, hub=hub, retry_wait=0)
    _seed_local(reg)
    assert store.push("model.best", name="m1").ok
    assert hub.calls.count("create_commit") == 3


@pytest.mark.parametrize("status_code", [429, 503])
def test_push_retries_rate_limits_and_server_errors(tmp_path: Path, status_code: int) -> None:
    hub = FakeHub()
    hub.commit_errors = [FakeHTTPError(status_code), FakeHTTPError(status_code)]
    reg, store, hub = make(tmp_path, hub=hub, retry_wait=0)
    _seed_local(reg)
    assert store.push("model.best", name="m1").ok
    assert hub.calls.count("create_commit") == 3


def test_push_reports_how_much_landed_when_retries_run_out(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub()
    hub.commit_errors = [None, TimeoutError("slow"), TimeoutError("slow")]
    reg, store, hub = make(root, hub=hub, retry_wait=0, push_attempts=2)
    _seed_local(reg)
    monkeypatch.setattr(hashing, "BATCH_FILES", 1)  # one file per commit
    res = store.push("model.best", name="m1")
    assert not res.ok and len(res.pushed) == 1
    assert "1 of 2 files were uploaded, 1 were not" in res.errors[0]
    assert "Run push again" in res.errors[0]
    rest = store.push("model.best", name="m1")  # the rerun sends only what is missing
    assert rest.ok and len(rest.pushed) == 1 and rest.pushed != res.pushed


def _two_pointers(root: Path, hub: FakeHub) -> tuple[Path, Path]:
    """A pointer whose file is on the Hub and one whose file is not."""
    _seed_hub(hub)
    kept, gone = root / WEIGHTS, root / "models/m2/best.safetensors"
    gone.parent.mkdir(parents=True)
    kept.parent.mkdir(parents=True, exist_ok=True)
    write_pointer(kept, Pointer(WEIGHTS, "a" * 64, 5000))
    write_pointer(gone, Pointer("models/m2/best.safetensors", "b" * 64, 10))
    return pointer_path(kept), pointer_path(gone)


def test_prune_pointers_lists_then_removes_only_stale_ones(root: Path) -> None:
    reg, store, hub = make(root)
    kept, gone = _two_pointers(root, hub)
    dry = store.prune_pointers()
    assert dry.ok and dry.stale == [reg.relative_path(gone)] and not dry.removed and gone.exists()
    res = store.prune_pointers(dry_run=False)
    assert res.ok and res.removed == [reg.relative_path(gone)]
    assert kept.exists() and not gone.exists()


def test_prune_pointers_removes_nothing_when_the_hub_fails(root: Path) -> None:
    _reg, store, hub = make(root)
    kept, gone = _two_pointers(root, hub)
    hub.fail = ConnectionError("offline")
    res = store.prune_pointers(dry_run=False)
    assert not res.ok and not res.removed and kept.exists() and gone.exists()
    assert "ConnectionError" in res.errors[0]


def test_prune_pointers_skips_an_unreadable_pointer(root: Path) -> None:
    _reg, store, hub = make(root)
    _kept, gone = _two_pointers(root, hub)
    gone.write_text("not json")
    res = store.prune_pointers(dry_run=False)
    assert not res.ok and not res.removed and gone.exists()
    assert "unreadable pointer" in res.errors[0]


def test_prune_pointers_keeps_a_pointer_whose_pinned_version_can_still_be_fetched(
    root: Path,
) -> None:
    reg, store, hub = make(root)
    csv = reg.resolve("results.csv", name="sweep", seed=1)
    csv.parent.mkdir(parents=True)
    csv.write_text("rows\n")
    assert store.push("results.csv", cleanup=True, name="sweep", seed=1).cleaned == [CSV]
    hub.delete(RESULTS.repo_id, CSV)  # gone from the head, still in the commit the pointer pins
    assert store.status_report().stale_pointers == []
    dry = store.prune_pointers(dry_run=False)
    assert dry.ok and dry.stale == [] and pointer_path(csv).exists()
    assert store.fetch("results.csv", enable=True, name="sweep", seed=1).ok
    assert csv.read_text() == "rows\n"


def test_a_pointer_whose_pinned_commit_is_gone_is_not_stale_while_the_file_is_on_the_hub(
    root: Path,
) -> None:
    reg, store, hub = make(root)
    csv = reg.resolve("results.csv", name="sweep", seed=1)
    csv.parent.mkdir(parents=True)
    csv.write_text("rows\n")
    hub.put(RESULTS.repo_id, CSV, b"rows\n")
    gone_commit = "0" * 40  # e.g. the Hub history was squashed after the pointer was written
    write_pointer(csv, Pointer(CSV, hashlib.sha256(b"rows\n").hexdigest(), 5, gone_commit))
    csv.unlink()
    assert store.status_report().stale_pointers == []
    dry = store.prune_pointers(dry_run=False)
    assert dry.ok and dry.stale == [] and pointer_path(csv).exists()


def test_prune_pointers_looks_only_at_tracked_pointers_like_status(root: Path) -> None:
    _reg, store, hub = make(root)
    _kept, gone = _two_pointers(root, hub)
    for stray in ("results/notes.txt", ".cache/models/m3/best.safetensors"):
        (root / stray).parent.mkdir(parents=True, exist_ok=True)
        write_pointer(root / stray, Pointer(stray, "c" * 64, 1))
    dry = store.prune_pointers()
    assert dry.ok and dry.stale == [store.registry.relative_path(gone)]
    assert store.status_report().stale_pointers == dry.stale


def test_push_ignores_pointers_and_never_touches_them(root: Path) -> None:
    reg, store, hub = make(root)
    _kept, gone = _two_pointers(root, hub)
    _seed_local(reg)
    calls_before = len(hub.calls)
    assert store.push("model.best", name="m1").ok and gone.exists()
    asked = hub.calls[calls_before:]
    assert asked.count("get_paths_info") == 2, "the push and its verify, no pointer scan"


def test_push_respects_max_push_files(root: Path) -> None:
    reg, store, hub = make(root, max_push_files=1)
    _seed_local(reg)
    res = store.push("model.best", name="m1")
    assert not res.ok and "max_push_files" in res.errors[0] and "create_commit" not in hub.calls


def test_max_push_files_counts_each_repo_on_its_own(root: Path) -> None:
    reg, store, _hub = make(root, max_push_files=1)
    (root / "models" / "m1").mkdir(parents=True)
    (root / "models" / "m1" / "best.safetensors").write_bytes(BLOB)
    _csv = reg.resolve("results.csv", name="sweep", seed=1)
    _csv.parent.mkdir(parents=True)
    _csv.write_text("rows\n")
    pushed = store.push_tracked()
    assert pushed.ok and len(pushed.pushed) == 2, "one file per repo, two repos"


def test_verify_detects_missing_and_different_content(root: Path) -> None:
    reg, store, hub = make(root)
    _seed_local(reg)
    res = store.verify("model.best", name="m1")
    assert not res.ok and all("not on the Hub" in e for e in res.errors)
    _seed_hub(hub)
    assert store.verify("model.best", name="m1").ok
    hub.put(MODELS.repo_id, "m1/best.safetensors", b"v" * 5000)  # same size, other content
    res = store.verify("model.best", name="m1")
    assert not res.ok and any("differs" in e for e in res.errors)


def test_cleanup_only_after_verify(root: Path) -> None:
    reg, store, hub = make(root)
    _seed_local(reg)
    files = reg.files("model.best", name="m1")
    bad = store.verify("model.best", name="m1")  # nothing on the Hub yet
    assert not bad.ok and store.cleanup("model.best", bad, name="m1") == []
    assert all(p.is_file() for p in files), "nothing deleted without verification"
    _seed_hub(hub)
    good = store.verify("model.best", name="m1")
    assert good.ok
    files[0].write_bytes(b"changed after verification")
    assert store.cleanup("model.best", good, name="m1") == [SIDECAR], "the changed file is kept"
    assert files[0].is_file() and not files[1].exists()


def test_cleanup_leaves_pointers_and_spares_markers(root: Path) -> None:
    reg, store, _hub = make(root)
    _seed_local(reg)
    main = reg.resolve("model.best", name="m1")
    reg.mark_complete("model.best", name="m1")
    res = store.push("model.best", name="m1")
    assert res.ok and sorted(store.cleanup("model.best", res, name="m1")) == [SIDECAR, WEIGHTS]
    pointer = read_pointer(main)
    assert pointer and pointer.sha256 == hashlib.sha256(BLOB).hexdigest()
    assert (
        pointer.size == len(BLOB)
        and pointer.path == WEIGHTS
        and pointer.revision == res.revisions[WEIGHTS]
    )
    assert reg.is_complete("model.best", name="m1") and not main.exists()
    names = sorted(p.name for p in main.parent.iterdir())
    assert names == ["best.json.hfref", "best.safetensors.done", "best.safetensors.hfref"], names
    # markers and pointers are never deleted, even when listed explicitly
    extra = [main.with_name(main.name + ".done"), pointer_path(main)]
    cleaned = store._cleanup_paths(extra, res)  # pyright: ignore[reportPrivateUsage]
    assert cleaned == [] and all(p.exists() for p in extra)
    assert POINTER_SUFFIX == ".hfref"


def test_push_with_cleanup_flag_removes_only_verified_files(root: Path) -> None:
    reg, store, _hub = make(root)
    _seed_local(reg)
    res = store.push("model.best", cleanup=True, name="m1")
    assert res.ok and sorted(res.cleaned) == [SIDECAR, WEIGHTS]
    assert not any(p.is_file() for p in reg.files("model.best", name="m1"))
    reg2, store2, hub2 = make(root, hub=FakeHub(fail=OSError("down")))
    _seed_local(reg2)
    res2 = store2.push("model.best", cleanup=True, name="m1")
    assert not res2.ok and res2.cleaned == [] and reg2.exists("model.best", name="m1")
    assert hub2.calls


def test_status_states(root: Path) -> None:
    reg, store, hub = make(root)
    assert [s.state for s in store.status("model.best", name="m1")] == [MISSING, MISSING]
    _seed_local(reg)
    assert [s.state for s in store.status("model.best", name="m1")] == [LOCAL_ONLY, LOCAL_ONLY]
    store.push("model.best", name="m1")
    rows = store.status("model.best", name="m1")
    assert [s.state for s in rows] == [IN_SYNC, IN_SYNC] and rows[0].local_size == len(BLOB)
    assert rows[0].remote_hash == hashlib.sha256(BLOB).hexdigest()[:12]
    reg.resolve("model.best", name="m1").write_bytes(b"z" * 10)
    assert store.status("model.best", name="m1")[0].state == LOCAL_NEWER
    reg.resolve("model.best", name="m1").unlink()
    assert store.status("model.best", name="m1")[0].state == REMOTE_ONLY
    assert hub.calls


def test_status_unknown_without_a_route_and_routing_rules(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    hub = FakeHub()
    store = HubStore(reg, ROUTES, api=hub)
    row = store.status("plain")[0]
    assert row.state == UNKNOWN and "no Hub repo" in row.note
    assert store.route("models/a/b.safetensors") == (MODELS, "a/b.safetensors")
    assert store.route("results/x/y.csv") == (RESULTS, "results/x/y.csv")
    nested = HubStore(reg, {"results": RESULTS, "results/big": MODELS})
    assert (
        nested.route("results/big/z.csv")[0] == MODELS
        and nested.route("results/small.csv")[0] == RESULTS
    )
    assert nested.route("results/z.csv")[0] == RESULTS
    with pytest.raises(ValueError):  # a prefix must end at a folder boundary
        HubStore(reg, {"results": RESULTS}).route("resultsX/z.csv")
    single = HubStore(reg, RESULTS)
    assert single.route("anything/at/all.txt") == (RESULTS, "anything/at/all.txt")


def test_interrupt_during_fetch_leaves_nothing(root: Path) -> None:
    reg, store, hub = make(root)
    _seed_hub(hub)

    def interrupted(*_a: object, **_k: object) -> Path:
        raise KeyboardInterrupt

    store._download = interrupted  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(KeyboardInterrupt):  # never swallowed
        store.fetch("model.best", enable=True, name="m1")
    assert not [p for p in root.rglob("*") if p.name.startswith(".hubshelf-")]
    assert not reg.exists("model.best", name="m1")


def test_from_config_run_from_a_subfolder_uses_the_project_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in TOKEN_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    write_project(tmp_path)
    csv = tmp_path / "results" / "a.csv"
    csv.parent.mkdir()
    csv.write_text("x\n", encoding="utf-8")
    hub = FakeHub()
    tokens: list[str | None] = []

    def hf_api(token: str | None = None) -> FakeHub:  # stands in for HfApi: records the token
        tokens.append(token)
        return hub

    monkeypatch.setattr("huggingface_hub.HfApi", hf_api)
    monkeypatch.chdir(csv.parent)
    store = HubStore.from_config(download=hub.download)
    assert store._push_paths([csv]).ok  # pyright: ignore[reportPrivateUsage]
    assert tokens and set(tokens) == {PROJECT_TOKEN}


def test_fetch_brings_back_the_version_recorded_in_the_pointer(tmp_path: Path) -> None:
    reg, store, hub = make(tmp_path)
    csv = reg.resolve("results.csv", name="eval", seed=1)
    csv.parent.mkdir(parents=True)
    csv.write_bytes(b"v1 rows\n")
    assert store.push("results.csv", cleanup=True, name="eval", seed=1).ok
    hub.put(RESULTS.repo_id, "results/eval_seed1.csv", b"v2 rows, from the other machine\n")
    fetched = store.fetch("results.csv", enable=True, name="eval", seed=1)
    assert fetched.ok and csv.read_bytes() == b"v1 rows\n", "the pointer pins v1"
    assert not pointer_path(csv).exists()


def test_fetch_latest_ignores_the_pointer(tmp_path: Path) -> None:
    reg, store, hub = make(tmp_path)
    csv = reg.resolve("results.csv", name="eval", seed=1)
    csv.parent.mkdir(parents=True)
    csv.write_bytes(b"v1 rows\n")
    assert store.push("results.csv", cleanup=True, name="eval", seed=1).ok
    hub.put(RESULTS.repo_id, "results/eval_seed1.csv", b"v2 rows\n")
    fetched = store.fetch("results.csv", enable=True, latest=True, name="eval", seed=1)
    assert fetched.ok and csv.read_bytes() == b"v2 rows\n"


def test_a_pointer_without_a_revision_refuses_a_different_hub_copy(tmp_path: Path) -> None:
    reg, store, hub = make(tmp_path)
    csv = reg.resolve("results.csv", name="eval", seed=1)
    csv.parent.mkdir(parents=True)
    old = b"v1 rows\n"
    write_pointer(csv, Pointer("results/eval_seed1.csv", hashlib.sha256(old).hexdigest(), len(old)))
    hub.put(RESULTS.repo_id, "results/eval_seed1.csv", b"v2 rows\n")
    fetched = store.fetch("results.csv", enable=True, name="eval", seed=1)
    assert not fetched.ok and fetched.error and "latest" in fetched.error
    assert not csv.exists() and pointer_path(csv).exists(), "nothing replaced, pointer kept"


def _two_repos_at_different_commits(reg: Registry, hub: FakeHub) -> tuple[Path, Path]:
    """The weights in the models repo and a CSV in the results repo, on the Hub and on disk."""
    _seed_local(reg)
    csv = reg.resolve("results.csv", name="sweep", seed=1)
    csv.parent.mkdir(parents=True)
    csv.write_text("rows\n")
    hub.put(RESULTS.repo_id, CSV, b"rows\n")
    _seed_hub(hub)
    assert hub.heads[MODELS.repo_id] != hub.heads[RESULTS.repo_id]
    return reg.resolve("model.best", name="m1"), csv


def test_a_fetch_from_two_repos_records_each_repo_commit(tmp_path: Path) -> None:
    reg, store, hub = make(tmp_path)
    weights, csv = _two_repos_at_different_commits(reg, hub)
    weights.unlink()
    csv.unlink()
    res = store.fetch_paths([weights, csv], enable=True)
    assert res.ok and res.revisions == {
        WEIGHTS: hub.heads[MODELS.repo_id],
        CSV: hub.heads[RESULTS.repo_id],
    }
    assert res.input_record()[CSV] == {
        "sha256": hashlib.sha256(b"rows\n").hexdigest(),
        "revision": hub.heads[RESULTS.repo_id],
    }


def test_cleanup_after_a_push_to_two_repos_pins_each_repo_commit(tmp_path: Path) -> None:
    reg, store, hub = make(tmp_path)
    weights, csv = _two_repos_at_different_commits(reg, hub)
    assert store.status_report().conflicts() == []  # equal everywhere: these become the bases
    weights.write_bytes(BLOB + b"more")
    csv.write_text("more rows\n")
    res = store.push_tracked(cleanup=True)
    assert res.ok and sorted(res.cleaned) == [WEIGHTS, CSV]
    weights_pointer, csv_pointer = read_pointer(weights), read_pointer(csv)
    assert weights_pointer and weights_pointer.revision == hub.heads[MODELS.repo_id]
    assert csv_pointer and csv_pointer.revision == hub.heads[RESULTS.repo_id]


def test_one_push_tracked_hashes_each_changed_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg, store, _hub = make(tmp_path)
    csv = reg.resolve("results.csv", name="sweep", seed=1)
    csv.parent.mkdir(parents=True)
    csv.write_text("aa\n")
    assert store.push("results.csv", name="sweep", seed=1).ok
    csv.write_text("bb\n")  # same size: every comparison has to hash
    hashed: list[Path] = []
    real = hashing.sha256

    def counting(path: Path) -> str:
        hashed.append(path)
        return real(path)

    for module in ("hubshelf.hashing", "hubshelf.hub", "hubshelf.results"):
        monkeypatch.setattr(f"{module}.sha256", counting)
    pushed = store.push_tracked()
    assert pushed.ok and pushed.pushed == ["results/sweep_seed1.csv"]
    assert hashed.count(csv) == 1, f"hashed {hashed.count(csv)} times"
