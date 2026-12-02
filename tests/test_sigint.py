"""Real SIGINT against a child process (POSIX only; Windows Ctrl+C is not covered here).

The child writes through ``atomic_path``, prints "ready", then sleeps. After SIGINT we expect status
130, one hubshelf line on stderr, no traceback, no ``.tmp`` file, and the old target untouched.
"""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

import pytest

CHILD = """
import signal, sys, time
from pathlib import Path
from hubshelf import interrupt
from hubshelf.atomic import atomic_path

signal.signal(signal.SIGINT, signal.default_int_handler)  # inherited "ignore" would hide the test
root = Path(sys.argv[1])
target = root / "out.txt"

def main() -> int:
    with atomic_path(target) as tmp:
        tmp.write_text("half written")
        print("ready", flush=True)
        time.sleep(60)
    return 0

sys.exit(interrupt.run_main(main))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals only")
def test_sigint_exits_130_cleanly(root: Path) -> None:
    (root / "out.txt").write_text("old")
    proc = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(root)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "ready"
    proc.send_signal(signal.SIGINT)
    _out, err = proc.communicate(timeout=30)
    assert proc.returncode == 130, (proc.returncode, err)
    assert "Traceback" not in err, err
    assert err.count("interrupted (Ctrl+C)") == 1, err
    leftovers = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    assert leftovers == ["out.txt"], leftovers
    assert (root / "out.txt").read_text() == "old"
