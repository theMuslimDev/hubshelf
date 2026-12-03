"""Weights helpers: safetensors plus JSON sidecar, config match, atomic. The tests that write
tensors are skipped without safetensors and numpy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from hubshelf import markers, weights
from hubshelf.weights import ConfigMismatchError


def _need_tensor_libraries() -> None:
    pytest.importorskip("safetensors")
    pytest.importorskip("numpy")


@dataclass
class Cfg:
    width: int
    depth: int


def _tensors() -> dict[str, object]:
    import numpy as np

    return {"w": np.full((2, 3), 2.0, dtype=np.float32), "b": np.zeros(3, dtype=np.float32)}


def test_roundtrip_with_dataclass_and_dict_configs(root: Path) -> None:
    _need_tensor_libraries()
    path = root / "m" / "best.safetensors"
    weights.save_weights(path, _tensors(), Cfg(8, 2), meta={"seed": 7}, framework="np")
    assert weights.weights_exist(path) and weights.sidecar_path(path) == path.with_suffix(".json")
    side = json.loads(path.with_suffix(".json").read_text())
    assert side["config"] == {"width": 8, "depth": 2} and side["meta"] == {"seed": 7}
    loaded, config = weights.load_weights(path, Cfg(8, 2), framework="np")
    assert config == {"width": 8, "depth": 2} and loaded["w"].tolist() == [[2.0] * 3] * 2
    weights.load_weights(path, {"width": 8, "depth": 2}, framework="np")
    weights.load_weights(path, framework="np")  # no expectation: no check
    assert not list(root.rglob("*.tmp"))


def test_saving_weights_clears_the_old_marker(root: Path) -> None:
    _need_tensor_libraries()
    path = root / "best.safetensors"
    weights.save_weights(path, _tensors(), Cfg(8, 2), framework="np")
    marker = markers.mark_complete(path)
    weights.save_weights(path, _tensors(), Cfg(8, 3), framework="np")
    assert not marker.exists(), "a rerun's weights are not complete until marked again"


def test_config_mismatch_names_the_field_and_returns_no_tensor(root: Path) -> None:
    _need_tensor_libraries()
    path = root / "best.safetensors"
    weights.save_weights(path, _tensors(), Cfg(8, 2), framework="np")
    for expected, field_name in (
        ({"width": 9, "depth": 2}, "width"),
        ({"width": 8}, "depth"),
        ({"width": 8, "depth": 2, "extra": 1}, "extra"),
    ):
        with pytest.raises(ConfigMismatchError, match=repr(field_name)):
            weights.load_weights(path, expected, framework="np")
    weights.load_weights(path, {"width": 8, "depth": 3}, ignore=("depth",), framework="np")


def test_missing_files_unknown_framework_and_bad_suffix(root: Path) -> None:
    for fn in (
        lambda: weights.load_weights(root / "none.safetensors"),
        lambda: weights.read_sidecar(root / "none.safetensors"),
    ):
        with pytest.raises(FileNotFoundError):
            fn()
    for fn2 in (
        lambda: weights.save_weights(root / "w.pth", {}, {}),
        lambda: weights.save_weights(
            root / "w.safetensors",
            {},
            {},
            framework="jax",  # pyright: ignore[reportArgumentType]
        ),
        lambda: weights.config_to_dict(42),
    ):
        with pytest.raises((ValueError, TypeError)):
            fn2()
    (root / "w.safetensors").write_bytes(b"x")
    (root / "w.json").write_text('{"nope": 1}')
    with pytest.raises(ValueError):
        weights.read_sidecar(root / "w.safetensors")


@dataclass
class ShapedCfg:
    shape: tuple[int, int]
    data_dir: Path


def test_tuple_and_path_fields_match_their_own_sidecar(tmp_path: Path) -> None:
    _need_tensor_libraries()
    path = tmp_path / "best.safetensors"
    config = ShapedCfg((64, 64), Path("data/train"))
    weights.save_weights(path, _tensors(), config, framework="np")
    _tensors_back, stored = weights.load_weights(path, config, framework="np")
    assert stored == {"shape": [64, 64], "data_dir": "data/train"}


def test_a_crash_while_saving_leaves_no_mismatched_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("safetensors")
    np = pytest.importorskip("numpy")
    import safetensors.numpy

    path = tmp_path / "best.safetensors"
    weights.save_weights(path, _tensors(), Cfg(8, 2), framework="np")

    def crash(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("killed while writing the weights")

    monkeypatch.setattr(safetensors.numpy, "save_file", crash)
    with pytest.raises(RuntimeError):
        weights.save_weights(path, {"w": np.zeros(1)}, Cfg(16, 4), framework="np")
    assert not weights.weights_exist(path), "the old sidecar must not describe new weights"
    with pytest.raises(FileNotFoundError):
        weights.load_weights(path, Cfg(8, 2), framework="np")


def test_importing_weights_does_not_import_safetensors_or_numpy() -> None:
    import subprocess
    import sys

    code = (
        "import sys, hubshelf.weights\n"
        "names = ('safetensors', 'numpy', 'torch')\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in names))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]", out
