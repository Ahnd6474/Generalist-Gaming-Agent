"""Isolated graph SFT memory limit and process-local compatibility."""

import os

import torch

from training.graph_fast_attention import install
from training.qwen_compat import install_qwen35_position_compat

limit = float(os.environ.get("GGA_GRAPH_MEMORY_GIB", "21"))
torch.cuda.set_per_process_memory_fraction(
    limit * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0
)
install_qwen35_position_compat()
print("GRAPH_SFT_KERNELS", install(), "memory_limit_gib", limit, flush=True)
