"""Clean Ctrl+C: ``cleanup_scope`` for what must not outlive a run, ``run_main`` to exit 130.

Code that creates something that must not outlive an interrupted run (a ``.tmp`` file, a scratch
directory) wraps the work in ``cleanup_scope``: the cleanup runs however the block ends, normally,
through an exception, or through Ctrl+C, which Python raises as ``KeyboardInterrupt`` and unwinds
like any other exception.

Wrap your entry point with ``sys.exit(run_main(main))``: Ctrl+C prints one line and exits with
status 130, without a traceback. Standard library only.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager

EXIT_INTERRUPTED = 130  # 128 + SIGINT, the shell convention
MESSAGE = "hubshelf: interrupted (Ctrl+C). Nothing is left half-written; rerun to resume."


@contextmanager
def cleanup_scope(fn: Callable[[], None]) -> Generator[None]:
    """Run ``fn`` when the body ends, however it ends; ``fn`` must be safe to call when there is
    nothing left to clean."""
    try:
        yield
    finally:
        fn()


def run_main(main: Callable[[], int | None]) -> int:
    """Call ``main()`` and return its exit status (``None`` counts as 0); Ctrl+C becomes one line on
    stderr and status 130, no traceback. Other exceptions propagate unchanged."""
    try:
        return main() or 0
    except KeyboardInterrupt:
        try:
            sys.stderr.write(MESSAGE + "\n")
            sys.stderr.flush()
        except KeyboardInterrupt:
            os._exit(EXIT_INTERRUPTED)  # a second Ctrl+C: leave now
        return EXIT_INTERRUPTED
