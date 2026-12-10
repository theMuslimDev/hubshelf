"""The doctor: plain read-only checks, the checklist text and the exit code."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from helpers import (
    MODELS,
    RESULTS,
    TOKEN_SETTINGS,
    FakeHub,
    make,
    write_project,
)
from hubshelf import doctor
from hubshelf.doctor import FAIL, INFO, PASS, WARN, Check
from hubshelf.hub import Repo

FAKE = "hf_" + "SECRET" * 5  # built at run time so this file holds no token-shaped literal


def test_render_marks_each_line_and_shows_fixes_for_problems_only() -> None:
    checks = [
        Check("a", PASS, "ok"),
        Check("b", INFO, "note", "info-fix"),
        Check("c", WARN, "meh", "warn-fix"),
        Check("d", FAIL, "broken", "fail-fix"),
    ]
    text = "\n".join(doctor.render(checks, doctor.MARKS))
    assert "[✓] a" in text and "[i] b" in text and "[!] c" in text and "[✗] d" in text
    assert "fix: warn-fix" in text and "fix: fail-fix" in text and "info-fix" not in text
    assert "1 PASS, 1 WARN, 1 FAIL, 1 INFO" in text and text.endswith("2 issue(s) found.")
    plain = "\n".join(doctor.render(checks, doctor.PLAIN_MARKS))
    assert "[+] a" in plain and "[x] d" in plain
    assert doctor.render([Check("a", PASS, "ok")])[-1] == "No issues found."


def test_exit_code_is_1_only_for_a_fail() -> None:
    assert doctor.exit_code([Check("a", PASS, "ok"), Check("b", WARN, "w")]) == 0
    assert doctor.exit_code([Check("a", FAIL, "f")]) == 1


def test_package_check_fails_or_informs_when_missing() -> None:
    assert doctor.check_package("pytest").status == PASS
    missing = doctor.check_package("no-such-package-hubshelf")
    assert missing.status == FAIL and missing.fix
    optional = doctor.check_package("no-such-package-hubshelf", optional_for="nothing")
    assert optional.status == INFO


def test_python_disk_env_and_token_checks(root: Path) -> None:
    assert doctor.check_python((3, 10), (3, 13, 1)).status == PASS
    too_old = doctor.check_python((3, 13), (3, 12, 4))
    assert too_old.status == FAIL and too_old.fix is not None
    assert (
        "Python 3.13 or newer" in too_old.fix and "conda" in too_old.fix and "venv" in too_old.fix
    )

    class Usage:
        def __init__(self, gb: float) -> None:
            self.free = int(gb * 1024**3)

    for gb, want in ((100, PASS), (10, WARN), (1, FAIL)):
        assert (
            doctor.check_disk(
                Path("/nonexistent/deep/path"), usage=lambda _p, g=gb: Usage(g)
            ).status
            == want
        )

    assert doctor.check_env_file(root / ".env").status == INFO
    path = root / ".env"
    path.write_text("HF_TOKEN_YOUR_MODELS=" + FAKE + "\n")
    if sys.platform != "win32":
        path.chmod(0o644)
        r = doctor.check_env_file(path)
        assert r.status == FAIL and r.fix == f"chmod 600 {path}"
        path.chmod(0o600)
    assert doctor.check_env_file(path).status == PASS
    results = doctor.check_tokens([MODELS, Repo("your-user/other", "model")], path, {})
    assert [r.status for r in results] == [PASS, WARN]
    text = repr(results)
    assert FAKE not in text and "HF_TOKEN_YOUR_MODELS from .env" in text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_a_token_only_in_a_refused_env_file_is_not_a_pass(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(f"HF_TOKEN_YOUR_MODELS={FAKE}\n", encoding="utf-8")
    path.chmod(0o644)
    [refused] = doctor.check_tokens([MODELS], path, {})
    assert refused.status == FAIL and "refused" in refused.detail and FAKE not in repr(refused)
    assert refused.fix == f"chmod 600 {path}"
    [from_environment] = doctor.check_tokens([MODELS], path, {"HF_TOKEN_YOUR_MODELS": FAKE})
    assert from_environment.status == PASS, "the environment does not need the file"


def test_token_check_uses_the_repo_token_variable(tmp_path: Path) -> None:
    repo = Repo(RESULTS.repo_id, "dataset", token_variable="MY_TOKEN")
    no_file = tmp_path / ".env"
    [found] = doctor.check_tokens([repo], no_file, {"MY_TOKEN": FAKE})
    assert found.status == PASS and found.detail == "MY_TOKEN from environment"
    [missing] = doctor.check_tokens([repo], no_file, {})
    assert missing.status == WARN and missing.detail.startswith("none of MY_TOKEN,")
    assert missing.fix == "add MY_TOKEN=... to .env"


def test_run_checks_checks_the_configured_token_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in TOKEN_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MY_TOKEN", FAKE)
    config_path = tmp_path / "hubshelf.toml"
    config_path.write_text(
        f'[repos.results]\nrepo_id = "{RESULTS.repo_id}"\ntoken_variable = "MY_TOKEN"\n',
        encoding="utf-8",
    )
    rows = {r.name: r for r in doctor.run_checks(config_path)}
    token_row = rows[f"token {RESULTS.repo_id}"]
    assert token_row.status == PASS and token_row.detail == "MY_TOKEN from environment"


def test_repo_check_reports_unreachable_and_public_repos(root: Path) -> None:
    _reg, store, _hub = make(root, hub=FakeHub(fail=ConnectionError("down")))
    assert [r.status for r in doctor.check_repos(store)] == [FAIL, FAIL]
    _reg, store2, _ = make(root, hub=FakeHub(private=False))
    assert [r.status for r in doctor.check_repos(store2)] == [WARN, WARN]
    _reg, store3, _ = make(root)
    assert [r.status for r in doctor.check_repos(store3)] == [PASS, PASS]


def test_run_checks_checks_machine_config_and_repos_online(root: Path) -> None:
    toml = root / "hubshelf.toml"
    toml.write_text(
        '[repos.results]\nrepo_id = "your-user/your-results"\ntype = "dataset"\n',
        encoding="utf-8",
    )
    _reg, store, _hub = make(root)
    names = [r.name for r in doctor.run_checks(toml, store=store)]
    assert names[:4] == ["python", "huggingface_hub", "safetensors", "config"]
    assert "token your-user/your-results" in names and "disk" in names
    assert not any(n.startswith("repo ") for n in names), "offline by default"
    online = {r.name: r for r in doctor.run_checks(toml, online=True, store=store)}
    assert online["repo your-user/your-results"].status == PASS
    missing = doctor.run_checks(root / "none.toml")
    config_row = next(r for r in missing if r.name == "config")
    assert config_row.status == FAIL and doctor.exit_code(missing) == 1


def test_run_checks_run_from_a_subfolder_checks_the_project_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in TOKEN_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    project = tmp_path.resolve()
    write_project(project)
    (project / "results").mkdir()
    monkeypatch.chdir(project / "results")
    rows = {r.name: r for r in doctor.run_checks()}
    assert rows[".env"].status == PASS
    assert str(project / ".env") in rows[".env"].detail
    token_row = rows[f"token {RESULTS.repo_id}"]
    assert token_row.status == PASS and token_row.detail.endswith("from .env")
