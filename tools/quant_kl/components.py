"""Per-component stored bytes and per-token decode bytes from safetensors headers.

Wraps tools.optkit.adapter (headers only). Decode bytes per token, MTP off,
single stream, batch 1 (Derived, assumes every trunk weight is read once per
token): routed experts count top_k/num_experts of their stored bytes; trunk
components (gdn, attention, hc, shared_expert, router, lm_head) count in full;
embed and ple are row gathers, counted as the bytes of the rows touched; mtp
and vision are not read. Scales stored with a tensor are counted with it.
"""

import argparse
import json
from pathlib import Path

from tools.optkit import adapter

FULL = ("gdn", "attention", "hc", "shared_expert", "router", "lm_head")
NOT_READ = ("mtp", "vision")


def decode_bytes(components: dict, cfg: dict) -> dict:
    """{component: bytes read per decoded token} from adapter components and a text config."""
    t = cfg["text_config"]
    out = {}
    for c, v in components.items():
        if c in NOT_READ:
            out[c] = 0
        elif c == "routed_experts":
            out[c] = v["bytes"] * t["num_experts_per_tok"] / t["num_experts"]
        elif c in FULL:
            out[c] = v["bytes"]
        elif c == "embed":
            out[c] = t["hidden_size"] * 2  # one BF16 row
        elif c == "ple":
            out[c] = None  # gather size depends on n-gram head layout; not derived here
        else:
            out[c] = None
    return out


def rows(path: str) -> list[dict]:
    b = adapter.breakdown(path)
    cfg = json.loads((Path(path) / "config.json").read_text())
    dec = decode_bytes(b["components"], cfg)
    return [{"component": c, "tensors": v["tensors"], "stored_bytes": v["bytes"],
             "stored_share": v["bytes"] / b["total_bytes"], "decode_bytes_per_token": dec[c],
             "checkpoint": b["path"]}
            for c, v in sorted(b["components"].items(), key=lambda kv: -kv[1]["bytes"])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True, help="JSONL path")
    a = ap.parse_args(argv)
    rs = rows(a.checkpoint)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rs)
    for r in rs:
        d = r["decode_bytes_per_token"]
        print(f"{r['component']:<16}{r['stored_bytes'] / 1e9:>9.3f} GB  decode/token "
              + ("n/a" if d is None else f"{d / 1e6:.2f} MB"))


if __name__ == "__main__":
    main()
