"""Fill card.md.tmpl from measured JSONL. Anything missing renders as "not measured".

Inputs (all JSONL, one record per line):
  --evals  summaries from `python -m evals.run` (kind == "summary"; field `model`)
  --kl     rows from `python -m tools.quant_kl` (fields model, category, kl_mean, kl_p99,
           top1_agreement, ppl_ref, ppl_cand, peak_gb); each row is KL against BF16
  --perf   harness run records: model_id, prompt_tokens, ttft_s, decode_tps,
           model_settings.qwen4_ple_ssd_offload, peak_rss_gb (or peak_mem_gb from a
           separate probe). Warm (prefix-cached) rows are skipped.
  --model-dir  sizes come from the files here.

Usage: python make_card.py --name NAME --variant oQ4h-mtp --model-dir DIR --ref-name BF16 \
  --compare-name OTHER --evals a.jsonl --kl k.jsonl --perf p.jsonl --out README.md
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
from pathlib import Path
from string import Template

NM = "not measured"
TASK_LABELS = {"gsm8k": "GSM8K", "humaneval": "HumanEval+", "tools": "tool calling", "vision": "vision",
               "needle": "needle"}
HERE = Path(__file__).parent


def fmt(v, nd=3) -> str:
    return NM if v is None else f"{v:.{nd}f}"


def read_jsonl(paths) -> list[dict]:
    return [json.loads(x) for p in paths for x in Path(p).read_text().splitlines() if x.strip()]


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def dir_size_gb(path: str | None) -> float | None:
    if not path or not Path(path).is_dir():
        return None
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9


# tensors stored beside a quantized weight; oQh is per-row (rscale) or grouped (oqh_scales/oqh_biases)
SIBLINGS = ("scales", "biases", "rscale", "oqh_scales", "oqh_biases", "oqh_signs")
DTYPE_BITS = {"BF16": 16, "F16": 16, "F32": 32, "I64": 64, "I32": 32, "U32": 32, "U8": 8, "BOOL": 8}


def tensor_headers(model_dir: str) -> dict[str, dict]:
    out = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        with open(f, "rb") as fh:
            h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        out.update({k: v for k, v in h.items() if k != "__metadata__"})
    return out


def bit_rows(model_dir: str) -> list[dict]:
    """One row per storage format: logical weights, stored bytes, effective bits/weight.

    A module is quantized when it has `.scales` (affine) or appears in config `omlx_oqh` (Hadamard);
    its scales, biases, rscale and signs count toward its storage. Logical size of a packed uint32
    weight is rows x packed_cols x 32 / bits.
    """
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    q = cfg.get("quantization") or {}
    oqh = (cfg.get("omlx_oqh") or {}).get("tensors", {})
    hdr = tensor_headers(model_dir)
    nbytes = {k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in hdr.items()}
    rows: dict[str, list] = {}

    def add(label, logical, stored):
        r = rows.setdefault(label, [0, 0])
        r[0] += logical
        r[1] += stored

    for k, v in hdr.items():
        mod, _, leaf = k.rpartition(".")
        if leaf != "weight" or not (mod in oqh or f"{mod}.scales" in hdr):
            if leaf in SIBLINGS and (mod in oqh or f"{mod}.scales" in hdr):
                continue  # counted with its weight
            add(v["dtype"], math.prod(v["shape"]), nbytes[k])
            continue
        if mod in oqh:
            e = oqh[mod]
            bits = e["bits"]
            label = (f"oQh Hadamard {bits}-bit, block {e['block']}"
                     + (f", group {e['group_size']}" if e.get("group_size") else ", per-row scale"))
        else:
            e = q.get(mod) if isinstance(q.get(mod), dict) else q
            bits = e["bits"]
            label = ("N-gram affine" if "ngram" in mod else "Affine") + f" {bits}-bit, group {e['group_size']}"
        logical = math.prod(v["shape"][:-1]) * v["shape"][-1] * 32 // bits
        stored = sum(nbytes.get(f"{mod}.{x}", 0) for x in ("weight",) + SIBLINGS)
        add(label, logical, stored)
    return [{"format": f, "logical": lg, "bytes": b, "ngram": f.startswith("N-gram")}
            for f, (lg, b) in sorted(rows.items(), key=lambda kv: (kv[0].startswith("N-gram"), kv[0]))]


def gb_str(b: int) -> str:
    return f"{b / 1e9:.1f} GB / {b / 2**30:.1f} GiB"


def weights_section(model_dir: str | None, compare: dict | None) -> str:
    if not model_dir or not (Path(model_dir) / "config.json").exists():
        return NM, NM
    rows = bit_rows(model_dir)
    tot_l, tot_b = sum(r["logical"] for r in rows), sum(r["bytes"] for r in rows)
    ng = sum(r["bytes"] for r in rows if r["ngram"])
    head = ["Loading mode", "Weight files loaded"] + ([f"`{compare['name']}`"] if compare else [])
    mem = [["N-gram table resident (default)", gb_str(tot_b)] + ([compare["resident"]] if compare else []),
           ["`qwen4_ple_ssd_offload` on", gb_str(tot_b - ng)] + ([compare["offload"]] if compare else [])]
    # formats under 0.005% of the weights (e.g. an I64 index) stay in the totals, not as rows
    bits = [[r["format"], f"{r['logical'] / 1e9:.3f}B", f"{100 * r['logical'] / tot_l:.2f}%",
             f"{r['bytes'] / 2**30:.3f} GiB", f"{8 * r['bytes'] / r['logical']:.2f}"]
            for r in rows if r["logical"] / tot_l >= 5e-5]
    bits.append(["**Total**", f"**{tot_l / 1e9:.3f}B**", "**100%**", f"**{tot_b / 2**30:.3f} GiB**",
                 f"**{8 * tot_b / tot_l:.3f}**"])
    return (table(head, mem) + "\n\nSizes of the weight files; context memory comes on top.",
            table(["Storage format", "Logical weights", "Share", "Tensor storage", "Effective bits/weight"], bits))


def quality_section(models: dict[str, str], evals, kl, ref: str) -> str:
    """models: column label -> model name. One column per model; `ref` is the BF16 column."""
    cols = list(models)
    ev = {(r["model"], r["task"]): r for r in evals if r.get("kind") == "summary" and not r.get("error")}
    kall = {r["model"]: r for r in kl if r.get("category") == "all"}
    rows = []
    for key, label, nd in [("kl_mean", "mean KL vs BF16", 5), ("kl_p99", "p99 KL vs BF16", 4),
                           ("top1_agreement", "top-1 agreement with BF16", 4), ("ppl_cand", "perplexity", 3)]:
        refppl = [r["ppl_ref"] for r in kall.values() if r.get("ppl_ref") is not None]
        cells = []
        for c in cols:
            if models[c] == ref:  # the reference has no KL against itself
                cells.append(fmt(statistics.mean(refppl), nd) if key == "ppl_cand" and refppl else "reference")
            else:
                cells.append(fmt((kall.get(models[c]) or {}).get(key), nd))
        rows.append([label] + cells)
    tasks = sorted({t for _, t in ev}) or ["gsm8k", "humaneval", "tools", "needle"]
    ref_missing = False
    for t in tasks:
        cells = []
        for c in cols:
            r = ev.get((models[c], t))
            if (not r or r.get("score") is None) and models[c] == ref:
                # the gate still blocks a missing candidate or comparison score
                cells.append("–")
                ref_missing = True
            elif not r or r.get("score") is None:
                cells.append(NM)
            else:
                cells.append(f"{r['score']:.3f} [{fmt(r.get('ci_low'), 3)}, {fmt(r.get('ci_high'), 3)}] n={r['n']}")
        rows.append([TASK_LABELS.get(t, t)] + cells)
    note = f"\n\n{ref} is too large to run the tasks on the test machine." if ref_missing else ""
    return table(["metric"] + cols, rows) + note


def perf_cells(perf, model: str) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in perf:
        # warm rows hit the prefix cache, so their TTFT is not prefill; the card reports cold only
        if r.get("model_id") != model or (r.get("cached_tokens") or 0) > 0 or str(r.get("cell", "")).endswith("/warm"):
            continue
        off = (r.get("model_settings") or {}).get("qwen4_ple_ssd_offload")
        groups.setdefault((off, r.get("prompt_tokens")), []).append(r)
    out = []
    for (off, ptok), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] or 0)):
        def med(k, rs=rs):
            v = [r[k] for r in rs if r.get(k) is not None]
            return statistics.median(v) if v else None

        tps = med("decode_tps")
        out.append({"offload": off, "prompt_tokens": ptok, "n": len(rs), "ttft_s": med("ttft_s"),
                    "tpot_ms": 1000 / tps if tps else None, "decode_tps": tps, "peak": med("peak_mem_gb") or med("peak_rss_gb")})
    return out


def show(o) -> str:
    return NM if o is None else ("on" if o else "off")


def speed_and_memory(perf, model: str) -> tuple[str, str]:
    cells = perf_cells(perf, model)
    if not cells:
        return NM, f"Resident memory: {NM}. Other memory tiers: {NM}."
    outs = sorted({r.get("output_tokens") for r in perf if r.get("model_id") == model and r.get("output_tokens")})
    lead = (f"{'/'.join(map(str, outs))} output tokens per request.\n\n") if outs else ""
    speed = lead + table(["offload", "prompt tokens", "runs", "first token, s", "decode tok/s"],
                  [[show(c["offload"]), str(c["prompt_tokens"]), str(c["n"]), fmt(c["ttft_s"], 2),
                    fmt(c["decode_tps"], 1)] for c in cells])
    peaks = {}
    for c in cells:
        if c["peak"] is not None:
            peaks[c["offload"]] = max(peaks.get(c["offload"], 0), c["peak"])
    mem = "; ".join(f"offload {show(o)}: {p:.1f} GB" for o, p in peaks.items()) or NM
    return speed, f"Peak process memory during the cold requests in Speed: {mem}."


def compat_table(hadamard: bool, tested: str) -> str:
    rows = [[f"oMLX (tested at {tested})", "Yes"]]
    if hadamard:
        rows += [["mlx-lm", "No (oQh codes are oMLX-only)"], ["mlx-vlm", "No (oQh codes are oMLX-only)"]]
    return table(["runtime", "loads this model"], rows)


def build(a) -> str:
    evals, kl, perf = read_jsonl(a.evals), read_jsonl(a.kl), read_jsonl(a.perf)
    models = {a.name: a.name, a.compare_name: a.compare_name, a.ref_name: a.ref_name}
    size = dir_size_gb(a.model_dir)
    speed, memory = speed_and_memory(perf, a.name)
    notes = Path(a.notes).read_text() if a.notes else ""
    compare = None
    if a.compare_dir:
        cr = bit_rows(a.compare_dir)
        cb, cn = sum(r["bytes"] for r in cr), sum(r["bytes"] for r in cr if r["ngram"])
        compare = {"name": a.compare_name, "resident": gb_str(cb), "offload": gb_str(cb - cn)}
    weights = weights_section(a.model_dir, compare)
    return Template(Path(a.template or HERE / "card.md.tmpl").read_text()).substitute(
        name=a.name, variant=a.variant, base_model=a.base_model, base_rev=a.base_rev,
        omlx_commit=a.omlx_commit, omlx_tested=a.omlx_tested or a.omlx_commit, machine=a.machine, repo=a.repo, ref_name=a.ref_name,
        compare_name=a.compare_name, size=NM if size is None else f"{size:.1f} GB",
        hadamard_tags="\n  - oqh\n  - hadamard" if a.hadamard else "",
        repo_id=a.repo_id or f"<user>/{a.name}",
        audience=Path(a.audience).read_text().strip() if a.audience else NM,
        hadamard_note=" (Hadamard-rotated codes, oMLX only)" if a.hadamard else "",
        memory=memory, speed=speed, weights=weights[0], storage=weights[1], compat=compat_table(a.hadamard, a.omlx_tested or a.omlx_commit),
        notes=("\n" + notes.strip() + "\n") if notes else "",
        mtp_settings=('"mtp_enabled": true, "mtp_fixed_depth": 1' if "## MTP speed" in notes else '"mtp_enabled": false'),
        mtp_line=("`mtp_enabled` with `mtp_fixed_depth: 1`: the built-in MTP head drafts tokens ahead. Faster than "
                  "MTP off in every case tested (MTP speed below)." if "## MTP speed" in notes
                  else "`mtp_enabled`: its speed effect on this checkpoint is not measured."),
        quality=quality_section(models, evals, kl, a.ref_name))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--model-dir")
    p.add_argument("--ref-name", default="Qwen4-35B-A3B-BF16")
    p.add_argument("--compare-name", default="mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
    p.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--base-rev", default="849378c8db0d4537b7c6731738147378729d8920")
    p.add_argument("--omlx-commit", default="46a31ded")
    p.add_argument("--omlx-tested", help="oMLX commits the served model was scored on, e.g. '46a31ded and 020e17c5'")
    p.add_argument("--machine", default="Apple M4 Max, 64 GB")
    p.add_argument("--repo", default="https://github.com/tc3oliver/llm-inference-systems")
    p.add_argument("--hadamard", action="store_true", help="oQh variant: oMLX-only loader")
    for k in ("evals", "kl", "perf"):
        p.add_argument(f"--{k}", nargs="*", default=[])
    p.add_argument("--compare-dir", help="the comparison model's directory; its weight sizes are computed the same way")
    p.add_argument("--repo-id", help="the Hugging Face repo, for the download command")
    p.add_argument("--audience", help="markdown file: who the model is for (prose, numbers from data/ only)")
    p.add_argument("--notes", help="markdown file appended after the run instructions (recipe, local patches)")
    p.add_argument("--template", help="card template; default card.md.tmpl next to this script")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    Path(a.out).write_text(build(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
