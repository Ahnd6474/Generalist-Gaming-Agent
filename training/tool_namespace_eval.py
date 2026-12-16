"""Registered exact-namespace diagnostic on the SAME learned1176 policy."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import ROOT
from . import tool_sft_eval as evaluator

SOURCE = evaluator.SOURCE + [
    "training/tool_namespace.py",
    "training/tool_namespace_eval.py",
]


def pins():
    import hashlib

    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in SOURCE}


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[sys.argv.index("--gpu") + 1]
    from . import tool_agent
    from .tool_namespace import NamespaceToolAgent

    evaluator.pins = pins
    # Process-local opt-in. No file or old benchmark runtime is changed.
    tool_agent.ToolDelegatingAgent = NamespaceToolAgent
    evaluator.main()
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    shard = int(sys.argv[sys.argv.index("--shard-index") + 1])
    path = out / "after" / ("shard" + str(shard) + ".json")
    result = json.loads(path.read_text())
    result["namespace_normalization"] = True
    path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
