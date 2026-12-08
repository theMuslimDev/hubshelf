"""hubshelf: keyed local artifact storage with the Hugging Face Hub as the store of truth.

Ask for an artifact by key, get a local path from a registry of path templates, and let the Hub keep
the verified copy. Importing this package loads only the standard library; ``huggingface_hub``,
``safetensors``, torch and numpy are imported inside the functions that need them.

Main entry points: ``Registry``, ``HubStore`` and ``Repo``, the ``markers`` / ``atomic`` /
``interrupt`` / ``env`` / ``weights`` modules. The ``hubshelf`` command is in ``hubshelf.cli``.
"""

from __future__ import annotations

import importlib.metadata
import logging

from hubshelf import atomic, env, interrupt, markers, pointers
from hubshelf.hub import HubStore, Repo
from hubshelf.registry import Entry, Registry
from hubshelf.results import (
    FetchResult,
    FileStatus,
    HubError,
    PointerPruneResult,
    PushResult,
    RepoProbe,
)

try:
    __version__ = importlib.metadata.version("hubshelf")
except importlib.metadata.PackageNotFoundError:  # run from a checkout that was never installed
    __version__ = "0+unknown"

# Silent unless the application configures logging; messages never contain token values.
logging.getLogger("hubshelf").addHandler(logging.NullHandler())

__all__ = [
    "Entry",
    "FetchResult",
    "FileStatus",
    "HubError",
    "HubStore",
    "PointerPruneResult",
    "PushResult",
    "Registry",
    "Repo",
    "RepoProbe",
    "__version__",
    "atomic",
    "env",
    "interrupt",
    "markers",
    "pointers",
]
