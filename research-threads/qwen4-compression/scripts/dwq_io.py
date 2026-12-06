# Pure helpers for dwq_train.py (numpy only, so tests run without mlx): lr schedule, data order,
# fp32 -> bf16/f16 bytes, and replacing tensors inside copied safetensors shards byte for byte.
import json, math, shutil, struct
from pathlib import Path
import numpy as np

PREFIX = "language_model."  # trainable-parameter names have no prefix; checkpoint tensor names do
ITEM = {"BF16": 2, "F16": 2, "F32": 4}


def lr_at(step, total, lr, warmup=20, floor=0.1):
    """Linear warmup, then cosine decay to floor * lr."""
    if step < warmup:
        return lr * (step + 1) / warmup
    c = 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return lr * (floor + (1 - floor) * c)


def order(n_seq, seed=0):
    """Fixed training order: the cache is grouped by category, so shuffle it. Step i uses order[i]."""
    return np.random.default_rng(seed).permutation(n_seq)


def to_bytes(arr, dtype):
    """float32 array -> raw bytes of the checkpoint dtype, round-to-nearest-even like mx astype."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if dtype == "F32":
        return a.tobytes()
    if dtype == "F16":
        return a.astype(np.float16).tobytes()
    if dtype == "BF16":
        u = a.view(np.uint32)
        u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        return u.tobytes()
    raise ValueError(f"unsupported dtype {dtype}")


def from_bytes(buf, dtype, shape):
    """Raw bytes of the checkpoint dtype -> float32 array."""
    if dtype == "BF16":
        return (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    return np.frombuffer(buf, dtype={"F16": np.float16, "F32": np.float32}[dtype]).astype(np.float32).reshape(shape)


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read_tensor(src_dir, name):
    """float32 value of one checkpoint tensor, found through the shard index."""
    src = Path(src_dir)
    shard = json.load(open(src / "model.safetensors.index.json"))["weight_map"][name]
    head, base = read_header(src / shard)
    e = head[name]
    lo, hi = e["data_offsets"]
    with open(src / shard, "rb") as f:
        f.seek(base + lo)
        return from_bytes(f.read(hi - lo), e["dtype"], e["shape"])


def write_checkpoint(src_dir, dst_dir, updates):
    """Copy every file of src_dir to dst_dir (new directory) and overwrite the tensors in `updates`
    ({tensor name: float32 array}). Shape and dtype are kept, so the data offsets never move.
    Returns the number of tensors replaced."""
    src, dst = Path(src_dir), Path(dst_dir)
    dst.mkdir(parents=True)
    wm = json.load(open(src / "model.safetensors.index.json"))["weight_map"]
    missing = [k for k in updates if k not in wm]
    if missing:
        raise KeyError(f"{len(missing)} tensors not in the checkpoint, e.g. {missing[0]}")
    for f in src.iterdir():
        if f.is_file():
            shutil.copyfile(f, dst / f.name)
    done = 0
    for shard in sorted({wm[k] for k in updates}):
        head, base = read_header(dst / shard)
        with open(dst / shard, "r+b") as f:
            for k in (k for k in updates if wm[k] == shard):
                e, new = head[k], np.asarray(updates[k])
                if list(new.shape) != e["shape"]:
                    raise ValueError(f"{k}: shape {list(new.shape)} != {e['shape']}")
                raw = to_bytes(new, e["dtype"])
                lo, hi = e["data_offsets"]
                if len(raw) != hi - lo:
                    raise ValueError(f"{k}: {len(raw)} bytes != {hi - lo}")
                f.seek(base + lo)
                f.write(raw)
                done += 1
    return done
