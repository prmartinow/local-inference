#!/usr/bin/env python3
"""Check this installation's index before invoking its existing credential-aware entrypoint."""
import os
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    service = Path(__file__).parent
    checked = subprocess.run([sys.executable, service / "check-memory-space.py"])
    if checked.returncode:
        raise SystemExit(checked.returncode)
    os.execv(sys.executable, [sys.executable, str(service / "original_hindsight_start.py"), *sys.argv[1:]])
