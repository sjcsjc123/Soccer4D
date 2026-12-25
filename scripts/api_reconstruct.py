#!/usr/bin/env python3
"""CLI wrapper for `soccer_recon.reconstruction.run_api_reconstruction`."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from soccer_recon.reconstruction.run_api_reconstruction import main
if __name__ == "__main__":
    main()
