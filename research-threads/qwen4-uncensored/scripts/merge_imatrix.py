"""Merge two oMLX imatrix caches: backbone keys from BACKBONE, mtp.* keys from MTP.

Usage: merge_imatrix.py BACKBONE.npz MTP.npz OUT.npz
Copy MTP.npz.json (the cache signature of the source the merged cache is used with) to OUT.npz.json yourself.
Also prints the relative L1 difference between the two inputs, per group, so the merge's reason is on record.
"""
import statistics as st
import sys
import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
assert set(a.files) == set(b.files), "key sets differ"
np.savez(sys.argv[3], **{k: (b[k] if k.startswith("mtp.") else a[k]) for k in a.files})
for name, keep in (("mtp", lambda k: k.startswith("mtp.")), ("backbone", lambda k: not k.startswith("mtp."))):
    d = [float(np.abs(a[k].astype(np.float64) - b[k]).sum() / max(np.abs(a[k].astype(np.float64)).sum(), 1e-30)) for k in a.files if keep(k)]
    print(f"{name}: {len(d)} keys, median {st.median(d):.3g}, max {max(d):.3g}, identical {sum(x == 0 for x in d)}")
