"""Shared locations for the standalone human demonstration toolkit."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
HOME=ROOT/'human_play'
RUNTIME=ROOT/'.tools/ui-expansion-training-v1/game-runtime'


def configure_runtime():
    for path in reversed([ROOT,ROOT/'kaggle',ROOT/'.tools/official-relay-check/site']):
        if str(path) not in sys.path:sys.path.insert(0,str(path))
    os.environ.setdefault('GGA_HARNESS_ROOT',str(RUNTIME/'generalist-gaming-agent'))
    harness=Path(os.environ['GGA_HARNESS_ROOT']).resolve()
    if str(harness) not in sys.path:sys.path.insert(0,str(harness))
