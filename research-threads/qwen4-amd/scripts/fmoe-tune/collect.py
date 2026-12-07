"""Collect fmoe-tune run outputs into sanitized JSONL for data/raw/fmoe-tune/.

usage: python collect.py EXPDIR SUITE OUT_JSONL
EXPDIR is the experiment directory outside the repository (runs/<SUITE>/r<round>-<arm>/...).
Only numbers, counts and hashes are written: no prompt or completion text (DATA_POLICY).
Unmeasured fields are null.
"""
import glob, hashlib, json, os, re, sys

IMAGE_ID = "ef02453dcb40"
VLLM = "0.35.0.dev0+g683f0b06219e"
KEEP = ["completed", "failed", "num_prompts", "max_concurrency", "duration", "total_input_tokens",
        "total_output_tokens", "request_throughput", "output_throughput", "total_token_throughput"]
LAT = ["ttft", "tpot", "itl", "e2el"]


def iso_map(order_log):
    """round/arm -> (start, end, isolation) from order.log."""
    out = {}
    for line in open(order_log):
        m = re.match(r"\[ab\] (\S+) round (\d+) arm (\S+) gpu\S* pre: (.*)", line)
        if m:
            out[(int(m[2]), m[3])] = {"start": m[1], "end": None, "isolation": None, "pre": m[4]}
        m = re.match(r"\[ab\] (\S+) end round (\d+) arm (\S+) (CLEAN|CONTAMINATED)", line)
        if m and (int(m[2]), m[3]) in out:
            out[(int(m[2]), m[3])].update(end=m[1], isolation=m[4])
    return out


def main(exp, suite, out_path):
    base = os.path.join(exp, "runs", suite)
    iso = iso_map(os.path.join(base, "order.log"))
    rows = []
    for d in sorted(glob.glob(os.path.join(base, "r*-*"))):
        m = re.match(r"r(\d+)-(.+)", os.path.basename(d))
        rnd, arm = int(m[1]), m[2]
        meta = iso.get((rnd, arm), {})
        common = {"suite": suite, "round": rnd, "arm": arm, "image_id": IMAGE_ID, "vllm": VLLM,
                  "round_start": meta.get("start"), "round_end": meta.get("end"),
                  "isolation": meta.get("isolation")}
        for f in sorted(glob.glob(os.path.join(d, "bench-c*.json"))):
            b = json.load(open(f))
            r = {"kind": "serve", **common, "input_len": 1024, "output_len": 256, "seed": 0}
            r.update({k: b.get(k) for k in KEEP})
            for l in LAT:
                for s in ("mean", "median", "p90", "p99", "std"):
                    r[f"{s}_{l}_ms"] = b.get(f"{s}_{l}_ms")
            rows.append(r)
        g = os.path.join(d, "gsm8k50.jsonl")
        if os.path.exists(g):
            recs = [json.loads(x) for x in open(g) if x.strip()]
            samples = [x for x in recs if x.get("kind") == "sample"]
            r = {"kind": "gsm8k50_evals_run", **common, "n": len(samples),
                 "accuracy": (sum(x["score"] for x in samples) / len(samples)) if samples else None,
                 "per_item": [[x["i"], x["score"], x.get("completion_tokens")] for x in samples],
                 "settings": samples[0].get("settings") if samples else None,
                 "sha256_of_raw_file": hashlib.sha256(open(g, "rb").read()).hexdigest()}
            rows.append(r)
        for res in glob.glob(os.path.join(d, "lmeval-gsm8k5", "**", "results_*.json"), recursive=True):
            j = json.load(open(res))
            t = j["results"]["gsm8k"]
            rows.append({"kind": "gsm8k5_lm_eval", **common, "lm_eval": j.get("lm_eval_version"),
                         "num_fewshot": j.get("n-shot", {}).get("gsm8k"),
                         "n_samples": (j.get("n-samples", {}).get("gsm8k") or {}).get("effective"),
                         **{k.replace(",", "__"): v for k, v in t.items() if isinstance(v, (int, float))}})
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(out_path, len(rows), "rows")


if __name__ == "__main__":
    main(*sys.argv[1:4])
