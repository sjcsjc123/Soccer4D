#!/usr/bin/env python3
"""CLI wrapper for `soccer_recon.rendering.webgl_video`."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from soccer_recon.rendering.webgl_video import main
if __name__ == "__main__":
    main()
