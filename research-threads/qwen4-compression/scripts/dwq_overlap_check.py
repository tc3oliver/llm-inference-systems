# Assert a DWQ training cache shares no sequence and no 32-token window with the held-out cache.
#   dwq_overlap_check.py TRAIN HELD [PRUNED]   with PRUNED, first drop the training sequences that share a window
#   with HELD and write the rest there; the assertion then runs on the pruned cache.
import json, sys
from pathlib import Path
import numpy as np

W = 32


def windows(tokens):
    return {tuple(r[i : i + W]) for r in tokens.tolist() for i in range(len(r) - W + 1)}


def overlap(train, held):
    """(identical sequences, shared 32-token windows) between two [n, T] token arrays."""
    seqs = {tuple(r) for r in train.tolist()} & {tuple(r) for r in held.tolist()}
    return len(seqs), len(windows(train) & windows(held))


def prune(ref, held):
    """Arrays of `ref` (an npz of a training cache) without the sequences sharing a window with held."""
    hw = windows(held)
    keep = np.array([not (windows(r[None]) & hw) for r in ref["tokens"]])
    return {k: ref[k][keep] for k in ref.files}, int((~keep).sum())


if __name__ == "__main__":
    ref = np.load(Path(sys.argv[1]) / "reference.npz")
    held = np.load(Path(sys.argv[2]) / "reference.npz")["tokens"]
    if len(sys.argv) > 3:
        kept, dropped = prune(ref, held)
        dest = Path(sys.argv[3]); dest.mkdir(parents=True)
        np.savez(dest / "reference.npz", **kept)
        meta = json.load(open(Path(sys.argv[1]) / "meta.json")) | {"dropped_overlapping": dropped}
        json.dump(meta, open(dest / "meta.json", "w"))
        print(f"dropped {dropped} of {len(ref['tokens'])} training sequences")
        ref = np.load(dest / "reference.npz")
    train = ref["tokens"]
    seqs, wins = overlap(train, held)
    print(f"train {train.shape} held-out {held.shape} identical sequences {seqs} shared {W}-windows {wins}")
    assert seqs == 0 and wins == 0, "training cache overlaps the held-out cache"
