# Assert a DWQ training cache shares no sequence and no 32-token window with the held-out cache.
import sys
from pathlib import Path
import numpy as np

W = 32


def windows(tokens):
    return {tuple(r[i : i + W]) for r in tokens.tolist() for i in range(len(r) - W + 1)}


def overlap(train, held):
    """(identical sequences, shared 32-token windows) between two [n, T] token arrays."""
    seqs = {tuple(r) for r in train.tolist()} & {tuple(r) for r in held.tolist()}
    return len(seqs), len(windows(train) & windows(held))


if __name__ == "__main__":
    train = np.load(Path(sys.argv[1]) / "reference.npz")["tokens"]
    held = np.load(Path(sys.argv[2]) / "reference.npz")["tokens"]
    seqs, wins = overlap(train, held)
    print(f"train {train.shape} held-out {held.shape} identical sequences {seqs} shared {W}-windows {wins}")
    assert seqs == 0 and wins == 0, "training cache overlaps the held-out cache"
