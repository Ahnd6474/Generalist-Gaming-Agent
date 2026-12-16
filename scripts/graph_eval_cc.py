#!/usr/bin/env python3
"""Relocatable host C compiler wrapper for provisioned Triton kernels."""

import os
import sys
from pathlib import Path

args = [
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1" if x == "-l:libcuda.so.1" else x
    for x in sys.argv[1:]
]
zig = Path(__file__).resolve().parent / "perf-build/ziglang/zig"
os.execv(str(zig), ["zig", "cc", *args])
