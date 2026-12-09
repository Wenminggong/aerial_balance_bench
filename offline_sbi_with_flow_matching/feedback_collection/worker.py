"""Isolate the Kit lifecycle from the resumable collection driver."""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

def main():
    from omni.isaac.lab.app import AppLauncher
    root, group, device, headless = sys.argv[1:]
    launcher = AppLauncher(headless=bool(int(headless)), device=device)
    try:
        from .simulation import collect
        collect(Path(root), group, device)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()

if __name__ == "__main__":
    main()
