"""Token lookup: precedence, .env parsing, names only, no values in messages or logs."""

from __future__ import annotations

import logging
import stat
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers import ROUTES, TEMPLATES
from hubshelf import HubStore, Registry, env

VARS = (
    "HF_TOKEN_YOUR_MODELS",
    "HF_TOKEN_CUSTOM",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    env.ENV_FILE_ENV,
)


@contextmanager
def clean_environ(**values: str) -> Generator[None]:
    """Only ``values`` among the token variables, for the length of the block."""
    with pytest.MonkeyPatch.context() as patch:
        for name in VARS:
            patch.delenv(name, raising=False)
        for name, value in values.items():
            patch.setenv(name, value)
        yield


def _env_file(root: Path, text: str, name: str = ".env") -> Path:
    path = root / name
    path.write_text(text, encoding="utf-8")
    if sys.platform != "win32":
        path.chmod(0o600)
    return path


def test_variable_names_come_from_the_repo_name() -> None:
    assert env.token_variable("your-user/your-models") == "HF_TOKEN_YOUR_MODELS"
    assert env.token_variable("your-user/My.Repo--v2") == "HF_TOKEN_MY_REPO_V2"
    assert env.token_names("a/b") == ("HF_TOKEN_B", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
    assert env.token_names("a/b", "HF_TOKEN_CUSTOM")[0] == "HF_TOKEN_CUSTOM"


def test_parse_quotes_export_comments_and_blank_lines(root: Path) -> None:
    path = _env_file(
        root,
        "# comment\n\nexport HF_TOKEN_A = 'one'\nHF_TOKEN_B=\"two\"\nHF_TOKEN_C=three\n"
        "not a pair\n=novalue\nEMPTY=\n",
    )
    assert env.load_env(path) == {
        "HF_TOKEN_A": "one",
        "HF_TOKEN_B": "two",
        "HF_TOKEN_C": "three",
        "EMPTY": "",
    }
    assert env.load_env(root / "missing.env") == {}


def test_precedence_specific_before_generic_and_environment_before_file(root: Path) -> None:
    repo = "your-user/your-models"
    path = _env_file(root, "HF_TOKEN_YOUR_MODELS=file-specific\nHF_TOKEN=file-generic\n")
    with clean_environ():
        assert env.token_for(repo, path) == "file-specific"
        assert env.token_for("your-user/other", path) == "file-generic"
    with clean_environ(HF_TOKEN_YOUR_MODELS="env-specific", HF_TOKEN="env-generic"):
        assert env.token_for(repo, path) == "env-specific", "environment beats file"
    with clean_environ(HF_TOKEN="env-generic"):
        assert env.token_for(repo, path) == "file-specific", (
            "specific (file) beats generic (environment)"
        )
    path2 = _env_file(root, "HF_TOKEN=\nHUGGING_FACE_HUB_TOKEN=legacy\n", "second.env")
    with clean_environ():
        assert env.token_for(repo, path2) == "legacy", "empty values are skipped"
    with clean_environ():
        assert env.token_for(repo, root / "none.env") is None
        assert env.token_for(repo, path, variable="HF_TOKEN_CUSTOM") == "file-generic"


def test_default_path_uses_hubshelf_env_or_cwd(root: Path) -> None:
    with clean_environ(HUBSHELF_ENV=str(root / "x.env")):
        assert env.default_path() == root / "x.env"
    with clean_environ():
        assert env.default_path() == Path.cwd() / ".env"


def test_present_variables_reports_names_and_places_only(root: Path) -> None:
    path = _env_file(root, "HF_TOKEN_YOUR_MODELS=secret-in-file\n")
    with clean_environ(HF_TOKEN="secret-in-env"):
        found = env.present_variables(
            ("HF_TOKEN_YOUR_MODELS", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"), path
        )
    assert found == {"HF_TOKEN_YOUR_MODELS": ".env", "HF_TOKEN": "environment"}
    assert "secret" not in repr(found)


def test_missing_message_names_variables_but_never_values(root: Path) -> None:
    secret = "do-not-print-me"
    path = _env_file(root, f"HF_TOKEN_YOUR_MODELS={secret}\nHF_TOKEN={secret}\n")
    with clean_environ(HF_TOKEN_YOUR_MODELS=secret):
        assert env.token_for("your-user/your-models", path) == secret
        message = env.missing_message("your-user/your-models", path)
    assert secret not in message
    assert "HF_TOKEN_YOUR_MODELS" in message and str(path) in message


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_group_readable_env_file_is_refused_with_the_reason_on_posix(root: Path) -> None:
    secret = "do-not-print-me"
    path = _env_file(root, f"HF_TOKEN={secret}\n")
    path.chmod(0o644)
    for call in (lambda: env.load_env(path), lambda: env.token_for("a/b", path)):
        with pytest.raises(env.InsecureEnvFileError) as caught:
            call()
        message = str(caught.value)
        assert str(path) in message and "mode 644" in message
        assert "chmod 600" in message and "will not read tokens" in message
        assert secret not in message
    path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert env.load_env(path) == {"HF_TOKEN": secret}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_a_group_writable_env_file_is_refused_as_such(root: Path) -> None:
    path = _env_file(root, "HF_TOKEN=x\n")
    path.chmod(0o620)
    with pytest.raises(env.InsecureEnvFileError, match="readable or writable by other users"):
        env.load_env(path)


class _StubHfApi:
    """Stands in for ``huggingface_hub.HfApi`` itself, so the real token lookup in ``HubStore``
    runs: records the token it was built with and fails every call with ``error``."""

    tokens: list[str | None] = []
    error: Exception = ConnectionError("offline")

    def __init__(self, token: str | None = None) -> None:
        _StubHfApi.tokens.append(token)

    def repo_info(self, repo_id: str, repo_type: str = "model") -> object:
        raise _StubHfApi.error


class _UnauthorizedError(Exception):
    def __init__(self) -> None:
        super().__init__("401 Client Error: Unauthorized")
        self.response = SimpleNamespace(status_code=401)


@contextmanager
def _stub_hf_api(error: Exception) -> Generator[None]:
    import huggingface_hub

    _StubHfApi.tokens, _StubHfApi.error = [], error
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(huggingface_hub, "HfApi", _StubHfApi)
        yield


def _store(root: Path, path: Path) -> HubStore:
    return HubStore(Registry(TEMPLATES, root), ROUTES, env_file=path)


def test_the_real_token_path_hands_the_token_over_and_never_leaks_it(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "do-not-print-me"
    path = _env_file(root, f"HF_TOKEN_YOUR_MODELS={secret}\n")
    caplog.set_level(logging.DEBUG, logger="hubshelf")
    with clean_environ(), _stub_hf_api(ConnectionError("offline")):
        store = _store(root, path)
        result = store.verify("model.best", name="m1")
        rows = store.status("model.best", name="m1")
    assert _StubHfApi.tokens and set(_StubHfApi.tokens) == {secret}, "the token reached HfApi"
    assert not result.ok and "ConnectionError" in result.errors[0]
    assert all(row.state == "unknown" for row in rows)
    assert caplog.messages, "the failure was logged"
    everything = repr(result) + repr(rows) + " ".join(caplog.messages)
    assert secret not in everything


def test_a_token_echoed_by_the_hub_library_is_redacted(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "do-not-print-me"
    path = _env_file(root, f"HF_TOKEN_YOUR_MODELS={secret}\n")
    echoing = ConnectionError(f"failed with Bearer {secret} and also hf_abcdefgh12345678")
    caplog.set_level(logging.DEBUG, logger="hubshelf")
    with clean_environ(), _stub_hf_api(echoing):
        store = _store(root, path)
        result = store.verify("model.best", name="m1")
        rows = store.status("model.best", name="m1")
    everything = repr(result) + repr(rows) + " ".join(caplog.messages)
    assert secret not in everything and "hf_abcdefgh12345678" not in everything
    assert "Bearer ***" in result.errors[0] and "hf_***" in result.errors[0]


def test_an_auth_failure_without_a_token_says_what_was_looked_for(root: Path) -> None:
    path = _env_file(root, "# no tokens here\n")
    with clean_environ(), _stub_hf_api(_UnauthorizedError()):
        result = _store(root, path).verify("model.best", name="m1")
    assert not result.ok
    text = result.errors[0]
    assert "Unauthorized" in text and "no token for your-user/your-models" in text
    assert "HF_TOKEN_YOUR_MODELS" in text and str(path) in text
    assert "stored login" in text
    assert _StubHfApi.tokens == [None], "no token was passed on"


def test_an_auth_failure_with_a_token_gets_no_missing_token_hint(root: Path) -> None:
    path = _env_file(root, "HF_TOKEN_YOUR_MODELS=some-token\n")
    with clean_environ(), _stub_hf_api(_UnauthorizedError()):
        result = _store(root, path).verify("model.best", name="m1")
    assert "Unauthorized" in result.errors[0] and "no token for" not in result.errors[0]
