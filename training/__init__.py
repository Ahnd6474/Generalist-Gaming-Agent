"""Training-only environment; privileged score readings never enter agent observations."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path(
    os.environ.get("GGA_HARNESS_ROOT", ROOT / "generalist-gaming-agent")
).resolve()
if not (HARNESS / "gga" / "protocol.py").is_file():
    raise RuntimeError("Set GGA_HARNESS_ROOT to the downloaded GGA dataset directory")
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))
