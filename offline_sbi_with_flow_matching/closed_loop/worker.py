"""Execute one independent Isaac scene in a fresh Kit interpreter."""
from __future__ import annotations

from pathlib import Path
import sys
import traceback

import numpy as np

from .protocol import read_manifest
from .simulation import batch


def main():
    directory, stage, goal, device, headless, *names = sys.argv[1:]
    root = Path(directory)
    from omni.isaac.lab.app import AppLauncher

    launcher = AppLauncher(headless=bool(int(headless)), device=device)
    try:
        with np.load(root / "prepared/disturbances.npz") as archive:
            sources = dict(archive)
        batch(root, read_manifest(root), sources, stage, names, float(goal), device)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
