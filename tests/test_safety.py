"""Repo hygiene: no token-shaped strings, .env ignored, lazy imports."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".pyright",
    "build",
    "dist",
    ".venv",
    "node_modules",
}
SKIP_NAMES = {".env"}  # gitignored, never tracked
TOKEN_SHAPES = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
]


def tracked_looking_files() -> list[Path]:
    out: list[Path] = []
    for path in ROOT.rglob("*"):
        relative_path = path.relative_to(ROOT)
        if (
            path.is_file()
            and not (set(relative_path.parts) & SKIP_DIRS)
            and path.name not in SKIP_NAMES
            and not any(part.endswith(".egg-info") for part in relative_path.parts)
            and path.suffix not in {".pyc", ".safetensors"}
        ):
            out.append(path)
    return out


def find_tokens(text: str) -> list[str]:
    return [m.group(0) for shape in TOKEN_SHAPES for m in shape.finditer(text)]


def test_detector_recognises_token_shapes() -> None:
    fake = "hf_" + "A1b2C3d4E5" * 3  # built at run time so this file holds no token-shaped literal
    assert find_tokens(f"HF_TOKEN={fake}") == [fake]
    assert find_tokens("HF_TOKEN_YOUR_MODELS=") == [] and find_tokens("hf_short") == []


def test_no_tracked_looking_file_contains_a_token() -> None:
    files = tracked_looking_files()
    assert any(p.name == "pyproject.toml" for p in files), "scan found the project"
    hits = {
        str(p.relative_to(ROOT)): find_tokens(p.read_text(encoding="utf-8", errors="ignore"))
        for p in files
    }
    bad = {k: ["<redacted>"] * len(v) for k, v in hits.items() if v}
    assert not bad, f"token-shaped strings in: {sorted(bad)}"


def test_env_is_ignored_and_the_example_has_no_values() -> None:
    ignore = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in ignore and "!.env.example" in ignore
    values = [
        line.split("=", 1)[1].strip()
        for line in (ROOT / ".env.example").read_text().splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    ] + [
        line.lstrip("# ").split("=", 1)[1].strip()
        for line in (ROOT / ".env.example").read_text().splitlines()
        if line.startswith("# HF_TOKEN=")
    ]
    assert values and all(v == "" for v in values), "the example must hold placeholders only"
    assert "HF_TOKEN_" in (ROOT / ".env.example").read_text()


def test_import_is_lazy() -> None:
    code = (
        "import sys, hubshelf\n"
        "names = ('huggingface_hub', 'torch', 'numpy', 'safetensors')\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in names)\n"
        "print(bad)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]", out


def test_every_python_floor_agrees() -> None:
    import json
    import tomllib

    from hubshelf.doctor import MIN_PYTHON

    want = ".".join(map(str, MIN_PYTHON))
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    ruff = tomllib.loads((ROOT / "ruff.toml").read_text())
    pyright = json.loads((ROOT / "pyrightconfig.json").read_text())
    assert pyproject["project"]["requires-python"] == f">={want}"
    assert ruff["target-version"] == "py" + want.replace(".", "")
    assert pyright["pythonVersion"] == want
    assert f"Python {want} or newer" in (ROOT / "README.md").read_text()


def test_the_huggingface_hub_floor_is_the_version_tested() -> None:
    import importlib.metadata
    import tomllib

    tested = (2, 4)  # the only huggingface_hub the tests and the error handling were checked with
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    [floor] = [
        d.removeprefix("huggingface_hub>=")
        for d in pyproject["project"]["dependencies"]
        if d.startswith("huggingface_hub")
    ]
    assert tuple(int(part) for part in floor.split(".")) == tested
    installed = importlib.metadata.version("huggingface_hub").split(".")
    assert (int(installed[0]), int(installed[1])) >= tested


def test_the_version_comes_from_the_package_metadata_and_states_are_one_literal() -> None:
    import importlib.metadata
    import typing

    import hubshelf
    from hubshelf import results

    assert hubshelf.__version__ == importlib.metadata.version("hubshelf")
    assert 'version = "' not in (ROOT / "src" / "hubshelf" / "__init__.py").read_text()
    constants = {
        value
        for name, value in vars(results).items()
        if name.isupper() and isinstance(value, str) and name != "CONFLICTS"
    }
    assert set(typing.get_args(results.SyncState)) == constants


def test_the_package_metadata_names_the_author_and_classifies_the_package() -> None:
    import tomllib

    from hubshelf.doctor import MIN_PYTHON

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["authors"] == [{"name": "Muhammed Mahmood"}], "a name only, no e-mail"
    want = ".".join(map(str, MIN_PYTHON))
    classifiers = project["classifiers"]
    assert f"Programming Language :: Python :: {want}" in classifiers
    assert "Development Status :: 3 - Alpha" in classifiers
    assert not any(c.startswith("License ::") for c in classifiers), "license = 'MIT' says it"
    assert "huggingface" in project["keywords"]
