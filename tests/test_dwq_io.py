import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research-threads/qwen4-compression/scripts"))
import dwq_io as d  # noqa: E402


def _shard(path, tensors):
    """tensors: {name: (dtype, shape, raw bytes)} -> a safetensors file."""
    head, off = {"__metadata__": {"format": "mlx"}}, 0
    for k, (dt, shape, raw) in tensors.items():
        head[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    h = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for _, _, raw in tensors.values():
            f.write(raw)


def _ckpt(root):
    root.mkdir()
    rng = np.random.default_rng(0)
    s = rng.normal(size=(2, 3)).astype(np.float32)
    _shard(root / "m-1.safetensors", {"a.scales": ("BF16", (2, 3), d.to_bytes(s, "BF16")),
                                      "a.weight": ("U32", (4,), bytes(range(16)))})
    _shard(root / "m-2.safetensors", {"b.biases": ("F16", (2,), np.zeros(2, np.float16).tobytes())})
    json.dump({"weight_map": {"a.scales": "m-1.safetensors", "a.weight": "m-1.safetensors",
                              "b.biases": "m-2.safetensors"}}, open(root / "model.safetensors.index.json", "w"))
    (root / "config.json").write_text("{}")


def test_bf16_rounds_to_nearest_even():
    x = np.array([1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-8, -0.1, 3.14159], np.float32)  # 2nd and 3rd are exact ties
    got = d.from_bytes(d.to_bytes(x, "BF16"), "BF16", (5,))
    assert got.tolist()[:3] == [1.0, 1.0, 1.0 + 2**-6]
    assert np.allclose(got, x, rtol=2**-8)


def test_write_checkpoint_replaces_only_listed_tensors(tmp_path):
    _ckpt(tmp_path / "src")
    new = np.full((2, 3), 0.5, np.float32)
    assert d.write_checkpoint(tmp_path / "src", tmp_path / "dst", {"a.scales": new}) == 1
    assert d.read_tensor(tmp_path / "dst", "a.scales").tolist() == new.tolist()
    # untouched tensor, other shard, other files and every header stay byte-identical
    for f in ("m-1.safetensors", "m-2.safetensors", "config.json"):
        a, b = (tmp_path / "src" / f).read_bytes(), (tmp_path / "dst" / f).read_bytes()
        assert len(a) == len(b)
    assert d.read_tensor(tmp_path / "dst", "b.biases").tolist() == [0, 0]
    ha, ba = d.read_header(tmp_path / "src/m-1.safetensors")
    hb, bb = d.read_header(tmp_path / "dst/m-1.safetensors")
    assert ha == hb and ba == bb
    lo, hi = ha["a.weight"]["data_offsets"]
    assert (tmp_path / "dst/m-1.safetensors").read_bytes()[ba + lo : ba + hi] == bytes(range(16))


def test_write_checkpoint_rejects_wrong_shape_and_name(tmp_path):
    _ckpt(tmp_path / "src")
    with pytest.raises(ValueError):
        d.write_checkpoint(tmp_path / "src", tmp_path / "d1", {"a.scales": np.zeros((3, 2), np.float32)})
    with pytest.raises(KeyError):
        d.write_checkpoint(tmp_path / "src", tmp_path / "d2", {"nope": np.zeros(1, np.float32)})


def test_order_is_a_fixed_permutation_and_resume_splits_it():
    o = d.order(900)
    assert sorted(o.tolist()) == list(range(900)) and o.tolist() == d.order(900).tolist()
    assert o[:10].tolist() + o[10:20].tolist() == o[:20].tolist()  # a resume at step 10 sees the same sequences


def test_lr_schedule():
    lrs = [d.lr_at(i, 900, 1e-5) for i in range(900)]
    assert lrs[0] == pytest.approx(1e-5 / 20) and lrs[19] == pytest.approx(1e-5)
    assert lrs[-1] == pytest.approx(1e-6, rel=0.01) and max(lrs) == pytest.approx(1e-5)


def test_overlap_prune_drops_only_sequences_sharing_a_window():
    import dwq_overlap_check as oc
    held = np.arange(100, dtype=np.int32)[None]
    bad = np.concatenate([np.arange(1000, 1020), np.arange(10, 50)])[None].astype(np.int32)  # shares a 32-window
    ok = np.arange(2000, 2060, dtype=np.int32)[None]
    ref = {"tokens": np.concatenate([bad, ok]), "x": np.array([0, 1])}

    class R(dict):
        files = ["tokens", "x"]
    kept, dropped = oc.prune(R(ref), held)
    assert dropped == 1 and kept["x"].tolist() == [1]
    assert oc.overlap(kept["tokens"], held) == (0, 0) and oc.overlap(bad, held)[1] > 0
