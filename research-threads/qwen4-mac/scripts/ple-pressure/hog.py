"""Hold N GB of incompressible memory and keep every page active (ple-memory-pressure.md).

Usage: python hog.py <GB>. Prints "ready" once filled; runs until killed.
"""
import sys
import time

import numpy as np

gb = int(sys.argv[1])
rng = np.random.default_rng(0)
# random bytes defeat macOS memory compression, so the pages must stay resident or go to swap
chunks = [rng.integers(0, 256, size=2**30, dtype=np.uint8) for _ in range(gb)]
print("ready", flush=True)
page = 16384
while True:
    for c in chunks:
        c[::page] += 1  # touch one byte per page so the pages stay active
    time.sleep(1)
