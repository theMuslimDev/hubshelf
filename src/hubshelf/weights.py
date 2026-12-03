"""Model weights on disk: a safetensors file plus a JSON sidecar (optional extra
``hubshelf[weights]``).

For a weights file ``p.safetensors`` the sidecar is ``p.json``. The sidecar holds
``schema_version``, your ``config`` (a plain dict or a dataclass: whatever you need to rebuild the
model) and free-form ``meta`` (provenance such as seed or step), which is never checked on load.
Weights only: no optimizer state.

``save_weights`` writes both files atomically, in an order that never leaves a mismatched pair: it
removes the old sidecar, writes the weights, then writes the new sidecar, so a crash in between
leaves weights without a sidecar, which ``load_weights`` refuses. It also removes the file's
``.done`` marker first: new weights are complete only once the step marks them again.
``load_weights`` checks the sidecar against the config you expect and raises
``ConfigMismatchError`` naming the first field that differs, before it returns any tensor.
Both sides are compared as JSON stores them, so tuple and ``Path`` fields match their own sidecar.
Tensors are passed as a ``{name: tensor}`` mapping;
``framework`` is ``"pt"`` (torch, default) or ``"np"`` (numpy). Neither torch, numpy nor safetensors
is imported until one of these functions runs.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from hubshelf.atomic import atomic_path, write_text_atomic
from hubshelf.markers import clear_marker

SCHEMA_VERSION = 1
Framework = Literal["pt", "np"]


class ConfigMismatchError(ValueError):
    """The sidecar config differs from the config the caller expects."""


def _backend(framework: Framework) -> Any:
    """The ``safetensors`` module for ``framework`` (imported on first use)."""
    if framework not in ("pt", "np"):
        raise ValueError(f"framework must be 'pt' or 'np', not {framework!r}")
    return importlib.import_module(
        "safetensors.numpy" if framework == "np" else "safetensors.torch"
    )


def sidecar_path(path: Path) -> Path:
    """``p.json`` beside ``p.safetensors``."""
    return path.with_suffix(".json")


def config_to_dict(config: Mapping[str, Any] | Any) -> dict[str, Any]:
    """A dict from a mapping or a dataclass instance, as JSON stores it (tuples become lists, other
    values such as ``Path`` become strings), so it compares equal to a sidecar read back."""
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        plain = dataclasses.asdict(config)
    elif isinstance(config, Mapping):
        plain = dict(config)  # pyright: ignore[reportUnknownArgumentType]
    else:
        raise TypeError(
            f"config must be a dict or a dataclass instance, not {type(config).__name__}"
        )
    return json.loads(json.dumps(plain, default=str))


def check_matches(
    expected: Mapping[str, Any], actual: Mapping[str, Any], *, ignore: tuple[str, ...] = ()
) -> None:
    """Raise ``ConfigMismatchError`` naming the first field that differs; fields in ``ignore`` are
    skipped."""
    for name in sorted(set(expected) | set(actual)):
        if name in ignore:
            continue
        if name not in expected or name not in actual:
            side = "sidecar" if name in actual else "expected config"
            raise ConfigMismatchError(f"config mismatch on {name!r}: only the {side} has it")
        if expected[name] != actual[name]:
            raise ConfigMismatchError(
                f"config mismatch on {name!r}: expected {expected[name]!r} "
                f"vs sidecar {actual[name]!r}"
            )


def save_weights(
    path: Path,
    tensors: Mapping[str, Any],
    config: Mapping[str, Any] | Any,
    *,
    meta: Mapping[str, Any] | None = None,
    framework: Framework = "pt",
) -> Path:
    """Write ``path`` (a ``.safetensors`` file) and its ``.json`` sidecar atomically; returns
    ``path``."""
    if path.suffix != ".safetensors":
        raise ValueError(f"{path} must end in .safetensors")
    module = _backend(framework)

    def write(tmp: Path) -> None:
        if framework == "np":
            module.save_file(dict(tensors), str(tmp))
        else:
            module.save_file(
                {k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp)
            )

    record = {
        "schema_version": SCHEMA_VERSION,
        "config": config_to_dict(config),
        "meta": dict(meta or {}),
    }
    clear_marker(path)  # new weights are not complete until the step marks them again
    sidecar_path(path).unlink(missing_ok=True)  # never an old config next to new weights
    with atomic_path(path) as tmp:
        write(tmp)
    write_text_atomic(sidecar_path(path), json.dumps(record, indent=2, default=str) + "\n")
    return path


def read_sidecar(path: Path) -> dict[str, Any]:
    """The parsed sidecar of a weights file; raises ``FileNotFoundError`` or ``ValueError``."""
    side = sidecar_path(path)
    if not side.is_file():
        raise FileNotFoundError(side)
    data: Any = json.loads(side.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "config" not in data:
        raise ValueError(f"{side} is not a hubshelf sidecar (no 'config')")
    return data  # pyright: ignore[reportUnknownVariableType]


def weights_exist(path: Path) -> bool:
    """True when both the weights file and the sidecar exist."""
    return path.is_file() and sidecar_path(path).is_file()


def load_weights(
    path: Path,
    expected: Mapping[str, Any] | Any | None = None,
    *,
    ignore: tuple[str, ...] = (),
    framework: Framework = "pt",
    device: str = "cpu",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load ``(tensors, sidecar config)`` from ``path``.

    With ``expected`` the sidecar config is compared to it first (``ConfigMismatchError`` on a
    difference, fields in ``ignore`` skipped). Missing files raise ``FileNotFoundError``; this
    function never touches the network.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    record = read_sidecar(path)
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ConfigMismatchError(
            f"config mismatch on 'schema_version': sidecar "
            f"{record.get('schema_version')!r} vs code {SCHEMA_VERSION!r}"
        )
    config: dict[str, Any] = dict(record["config"])
    if expected is not None:
        check_matches(config_to_dict(expected), config, ignore=ignore)
    module = _backend(framework)
    tensors: dict[str, Any] = (
        dict(module.load_file(str(path)))
        if framework == "np"
        else dict(module.load_file(str(path), device=device))
    )
    return tensors, config
