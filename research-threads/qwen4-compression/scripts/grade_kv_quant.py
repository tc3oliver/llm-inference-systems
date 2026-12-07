"""Grade the KV quantization runs (kv-quant-engaged.md): per-cell memory against the pre-request level, and the first
differing token between the off and affine4 completions. The completions stay outside the repository; only indices
and counts are written.

    python grade_kv_quant.py --raw raw.jsonl --mem mem-samples.jsonl --sidecar <outputs.jsonl> --model-dir DIR --out grade.json

Run with an interpreter that has `transformers`. The raw record timestamp is the request start (UTC)."""
import argparse, calendar, collections, json, statistics, time


def load(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def memory(raw, mem):
    out = []
    for r in raw:
        t = calendar.timegm(time.strptime(r["timestamp"], "%Y-%m-%dT%H:%M:%SZ"))
        win = [m["wired_plus_compressor_gb"] for m in mem if t <= m["t"] <= t + r["e2e_s"]]
        pre = [m["wired_plus_compressor_gb"] for m in mem if t - 15 <= m["t"] < t]
        out.append({"cell": r["cell"], "repeat": r["repeat"], "prompt_tokens": r["prompt_tokens"],
                    "peak_gb": round(max(win), 2) if win else None,
                    "pre_median_gb": round(statistics.median(pre), 2) if pre else None,
                    "delta_gb": round(max(win) - statistics.median(pre), 2) if win and pre else None})
    return out


def divergence(sidecar, model_dir, cells):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    by = collections.defaultdict(list)
    for r in load(sidecar):
        by[r["cell"]].append(r["text"])
    out = {}
    for length in cells:
        a, b = by.get("off/" + length, [])[-2:], by.get("affine4/" + length, [])[-2:]
        if not a or not b:
            continue
        ta, tb = tok.encode(a[0]), tok.encode(b[0])
        n = min(len(ta), len(tb))
        out[length] = {"first_differing_token": next((k for k in range(n) if ta[k] != tb[k]), n),
                       "tokens_off": len(ta), "tokens_affine4": len(tb),
                       "off_repeats_identical": a[0] == a[-1], "affine4_repeats_identical": b[0] == b[-1]}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("raw", "mem", "sidecar", "model-dir", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--cells", nargs="+", default=["62k", "125k"])
    a = p.parse_args()
    res = {"memory": memory(load(a.raw), load(a.mem)),
           "divergence": divergence(a.sidecar, getattr(a, "model_dir"), a.cells)}
    json.dump(res, open(a.out, "w"), indent=1)
