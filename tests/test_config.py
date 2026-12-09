"""hubshelf.toml: parsing, every kind of mistake, finding the file, and HubStore.from_config."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpers import FakeHub
from hubshelf import HubStore, Repo
from hubshelf.config import CONFIG_ENV, CONFIG_NAME, ConfigError, find_config, load_config
from hubshelf.registry import Entry

GOOD = """
root = "artifacts"

[keys]
"results.sweep" = "results/sweep_seed{seed}.csv"
"model.best" = { path = "models/{run}/best.safetensors", sidecars = [".json"] }

[repos.models]
repo_id = "your-user/your-models"
strip_prefix = true

[repos.results]
repo_id = "your-user/your-results"
type = "dataset"

[settings]
max_push_files = 5
"""


def _write(root: Path, text: str, name: str = CONFIG_NAME) -> Path:
    path = root / name
    path.write_text(text, encoding="utf-8")
    return path


def test_a_good_file_becomes_keys_repos_and_settings(root: Path) -> None:
    config = load_config(_write(root, GOOD))
    assert config.root == (root / "artifacts").resolve()
    assert config.keys["results.sweep"] == Entry("results/sweep_seed{seed}.csv")
    assert config.keys["model.best"] == Entry("models/{run}/best.safetensors", (".json",))
    assert config.repos["models"] == Repo("your-user/your-models", "model", True)
    assert config.repos["results"] == Repo("your-user/your-results", "dataset")
    assert config.max_push_files == 5 and config.allow_public is False
    assert config.registry().keys() == ["model.best", "results.sweep"]


def test_a_key_can_give_field_patterns_and_keep_its_marker_local(root: Path) -> None:
    text = (
        '[repos.a]\nrepo_id = "u/a"\n'
        '[keys]\nx = { path = "s{seed}.csv", fields = { seed = "[0-9]+" }, marker = false }\n'
    )
    config = load_config(_write(root, text))
    assert config.keys["x"] == Entry("s{seed}.csv", (), (("seed", "[0-9]+"),), False)
    registry = config.registry()
    assert registry.is_tracked("s42.csv") and not registry.is_tracked("sx.csv")


def test_root_defaults_to_the_files_folder_and_route_can_differ_from_the_label(root: Path) -> None:
    text = '[repos.big]\nrepo_id = "your-user/big"\nroute = "results/big"\n'
    config = load_config(_write(root, text))
    assert config.root == root.resolve()
    assert set(config.repos) == {"results/big"}


MISTAKES = [
    ("this is = not [valid", "not valid TOML"),
    ('[repos.a]\nrepo_id = "u/a"\n[oops]\nx = 1\n', "unknown entry 'oops'"),
    ("[keys]\nx = 'a'\n", "needs at least one [repos"),
    ('[repos.a]\nrepo_id = "just-a-name"\n', "repo_id"),
    ('[repos.a]\nrepo_id = "u/a"\ntype = "datset"\n', "type must be one of"),
    ('[repos.a]\nrepo_id = "u/a"\nstrip_prefix = "yes"\n', "strip_prefix"),
    ('[repos.a]\nrepo_id = "u/a"\ncolour = 1\n', "unknown entry 'colour'"),
    ('[repos.a]\nrepo_id = "u/a"\n[repos.b]\nrepo_id = "u/b"\nroute = "a"\n', "used twice"),
    ('[repos.a]\nrepo_id = "u/a"\n[keys]\nx = { sidecars = [".j"] }\n', "needs a 'path'"),
    ('[repos.a]\nrepo_id = "u/a"\n[keys]\nx = { path = "../x" }\n', "'..'"),
    (
        '[repos.a]\nrepo_id = "u/a"\n[keys]\nx = { path = "a{b}", sidecars = ["j"] }\n',
        "sidecar",
    ),
    ('[repos.a]\nrepo_id = "u/a"\n[keys]\nx = { path = "a", marker = "no" }\n', "'marker'"),
    ('[repos.a]\nrepo_id = "u/a"\n[keys]\nx = { path = "a", fields = { n = 1 } }\n', "regular"),
    (
        '[repos.a]\nrepo_id = "u/a"\n[keys]\nx = { path = "a{n}", fields = { m = "x" } }\n',
        "no such field",
    ),
    ('[repos.a]\nrepo_id = "u/a"\n[settings]\nmax_push_files = 0\n', "max_push_files"),
    ('[repos.a]\nrepo_id = "u/a"\n[settings]\nallow_public = 1\n', "allow_public"),
    ('root = 5\n[repos.a]\nrepo_id = "u/a"\n', "'root'"),
]


@pytest.mark.parametrize(("text", "mentions"), MISTAKES)
def test_mistakes_are_named_with_the_file_and_the_entry(
    root: Path, text: str, mentions: str
) -> None:
    path = _write(root, text)
    with pytest.raises(ConfigError) as caught:
        load_config(path)
    assert mentions in str(caught.value) and str(path) in str(caught.value)


def test_a_missing_or_unreadable_file_is_a_config_error(root: Path) -> None:
    with pytest.raises(ConfigError, match="nowhere.toml"):
        load_config(root / "nowhere.toml")


def test_the_file_is_found_in_a_parent_folder_or_through_the_environment(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(root, GOOD)
    sub = root / "a" / "b"
    sub.mkdir(parents=True)
    assert find_config(sub) == path.resolve()
    assert find_config(root / "a") == path.resolve()
    other = _write(root, GOOD, "other.toml")
    monkeypatch.setenv(CONFIG_ENV, str(other))
    assert load_config().path == other


def test_nothing_found_says_where_it_looked(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CONFIG_ENV, raising=False)
    monkeypatch.chdir(root)
    if find_config() is not None:
        pytest.skip("a hubshelf.toml exists above the temp folder")
    with pytest.raises(ConfigError) as caught:
        load_config()
    assert CONFIG_NAME in str(caught.value) and CONFIG_ENV in str(caught.value)


def test_from_config_builds_a_working_store(root: Path) -> None:
    path = _write(root, GOOD)
    hub = FakeHub()
    store = HubStore.from_config(path, api=hub, download=hub.download)
    assert store.registry.root == (root / "artifacts").resolve()
    assert store.max_push_files == 5 and store.allow_public is False
    target = store.registry.resolve("results.sweep", seed=1)
    target.parent.mkdir(parents=True)
    target.write_text("a,b\n1,2\n", encoding="utf-8")
    result = store.push("results.sweep", seed=1)
    assert result.ok and result.pushed == ["results/sweep_seed1.csv"]
    assert hub.repos["your-user/your-results"]["results/sweep_seed1.csv"] == b"a,b\n1,2\n"
