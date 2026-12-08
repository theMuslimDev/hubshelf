"""Registry: key to path resolution, field checks, sidecars, locate, state."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpers import TEMPLATES
from hubshelf import Entry, Registry
from hubshelf.pointers import Pointer, write_pointer
from hubshelf.registry import LOCAL, MISSING, POINTER, ROOT_ENV


def test_resolve_fills_fields_under_root(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    assert reg.resolve("results.csv", name="sweep", seed=3) == root / "results" / "sweep_seed3.csv"
    assert reg.fields("results.csv") == ["name", "seed"]
    assert reg.keys() == ["model.best", "plain", "results.csv"]
    assert "plain" in reg and "nope" not in reg


def test_missing_extra_and_unknown_are_errors(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    with pytest.raises(ValueError, match=r"needs field\(s\) \['seed'\]"):
        reg.resolve("results.csv", name="a")
    with pytest.raises(ValueError, match=r"no field\(s\) \['x'\]"):
        reg.resolve("plain", x=1)
    with pytest.raises(KeyError, match="unknown artifact key"):
        reg.resolve("results.cvs", name="a", seed=1)


def test_unsafe_field_values_and_templates_are_rejected(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    for bad in ("../x", "a/b", "a\\b", "..", ""):
        with pytest.raises(ValueError):
            reg.resolve("results.csv", name=bad, seed=1)
    for template in (
        "/abs/{a}.txt",
        "../{a}.txt",
        "a/../../{a}.txt",
        "C:/x/{a}.txt",
        "{a.b}.txt",
        "{a[0]}.txt",
    ):
        with pytest.raises(ValueError):
            Registry({"k": template}, root)
    with pytest.raises(ValueError):
        Registry({"k": Entry("a.txt", sidecars=("json",))}, root)


def test_resolve_applies_the_field_pattern_that_tracking_uses(tmp_path: Path) -> None:
    reg = Registry(
        {
            **TEMPLATES,
            "sweep": Entry("sweeps/s{seed}.csv", patterns=(("seed", "[0-9]+"),)),
            "note": Entry("notes/{title}.txt", patterns=(("title", "[a-z ]+"),)),
        },
        tmp_path,
    )
    with pytest.raises(ValueError, match=r"field name='run 1' does not match"):
        reg.resolve("results.csv", name="run 1", seed=1)
    with pytest.raises(ValueError, match=r"field seed='abc' does not match \[0-9\]\+"):
        reg.resolve("sweep", seed="abc")
    assert reg.resolve("sweep", seed=42) == tmp_path / "sweeps" / "s42.csv"
    note = reg.resolve("note", title="two words")  # the key's own pattern allows a space
    assert reg.is_tracked(reg.relative_path(note))


def test_nothing_hidden_is_resolved_or_tracked(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    with pytest.raises(ValueError, match="does not match"):
        reg.resolve("results.csv", name=".scratch", seed=1)
    assert not reg.is_tracked("results/.scratch_seed1.csv"), "the walk would never list it"
    assert not reg.is_tracked("results/.._seed1.csv")
    assert reg.is_tracked("results/a.b_seed1.csv"), "a dot inside a value is fine"
    for template in (".cache/{a}.txt", "a/.{a}.txt", "a/.b/{a}.txt"):
        with pytest.raises(ValueError, match="hidden"):
            Registry({"k": template}, root)


def test_a_field_named_like_a_method_parameter_is_rejected(root: Path) -> None:
    for name in ("key", "info", "update", "force", "check_hash"):
        with pytest.raises(ValueError, match=f"field {name!r} clashes"):
            Registry({"k": f"results/{{{name}}}.csv"}, root)


def test_locate_treats_str_as_key_and_path_as_path(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    assert reg.locate("plain") == root / "misc" / "plain.txt"
    assert reg.locate(Path("elsewhere/x.csv")) == Path("elsewhere/x.csv")
    with pytest.raises(KeyError):  # a typo never becomes a stray relative path
        reg.locate("elsewhere/x.csv")


def test_files_exists_and_sidecars(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    main, side = reg.files("model.best", name="m1")
    assert main == root / "models" / "m1" / "best.safetensors" and side == main.with_suffix(".json")
    assert not reg.exists("model.best", name="m1")
    main.parent.mkdir(parents=True)
    main.write_bytes(b"w")
    assert not reg.exists("model.best", name="m1"), "weights alone are not the artifact"
    side.write_text("{}")
    assert reg.exists("model.best", name="m1") and reg.state("model.best", name="m1") == LOCAL
    assert reg.exists(main) and not reg.exists(root / "nothing")


def test_state_pointer_and_missing(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    assert reg.state("plain") == MISSING
    write_pointer(reg.resolve("plain"), Pointer("misc/plain.txt", "ab" * 32, 3, "rev"))
    assert reg.state("plain") == POINTER and not reg.exists("plain")


def test_root_from_argument_env_or_cwd(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ROOT_ENV, str(root))
    assert Registry({}).root == root
    assert Registry({}, root / "sub").root == root / "sub"
    monkeypatch.delenv(ROOT_ENV)
    assert Registry({}).root == Path.cwd()


def test_atomic_context_replaces_main_file(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    with reg.atomic("plain") as tmp:
        tmp.write_text("hello")
        assert not reg.resolve("plain").exists()
    assert reg.resolve("plain").read_text() == "hello"
    assert not list(root.rglob("*.tmp"))


def test_relative_path_is_posix_and_rejects_outside_paths(root: Path) -> None:
    reg = Registry(TEMPLATES, root)
    assert reg.relative_path(reg.resolve("results.csv", name="a", seed=1)) == "results/a_seed1.csv"
    with pytest.raises(ValueError):
        reg.relative_path(Path("/definitely/elsewhere.txt"))
