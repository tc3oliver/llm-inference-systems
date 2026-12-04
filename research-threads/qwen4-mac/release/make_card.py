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
import statistics
from pathlib import Path
from string import Template

NM = "not measured"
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
    for t in tasks:
        cells = []
        for c in cols:
            r = ev.get((models[c], t))
            if (not r or r.get("score") is None) and models[c] == ref:
                # the gate still blocks a missing candidate or comparison score
                cells.append("not run: BF16 does not fit the test machine")
            elif not r or r.get("score") is None:
                cells.append(NM)
            else:
                cells.append(f"{r['score']:.3f} [{fmt(r.get('ci_low'), 3)}, {fmt(r.get('ci_high'), 3)}] n={r['n']}")
        rows.append([f"{t} score"] + cells)
    return table(["metric"] + cols, rows)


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
    speed = table(["offload", "prompt tokens", "runs", "TTFT s (median)", "TPOT ms (median)", "decode tok/s"],
                  [[show(c["offload"]), str(c["prompt_tokens"]), str(c["n"]), fmt(c["ttft_s"], 2),
                    fmt(c["tpot_ms"], 1), fmt(c["decode_tps"], 1)] for c in cells])
    peaks = {}
    for c in cells:
        if c["peak"] is not None:
            peaks[c["offload"]] = max(peaks.get(c["offload"], 0), c["peak"])
    mem = "; ".join(f"offload {show(o)}: {p:.1f} GB" for o, p in peaks.items()) or NM
    return speed, (f"Measured server-process RSS, sampled every 250 ms during cold requests up to the largest prompt above "
                   f"(a lower bound on the peak; mmap pages count once touched): {mem}. "
                   f"Memory tiers other than the test machine's: {NM}.")


def compat_table(hadamard: bool) -> str:
    h = "No (oQh codes are oMLX-only)" if hadamard else NM
    return table(["runtime", "loads this model"],
                 [["oMLX (commit in Provenance or later)", "Yes"], ["mlx-lm", h], ["mlx-vlm", h],
                  ["llama.cpp / other", NM]])


def build(a) -> str:
    evals, kl, perf = read_jsonl(a.evals), read_jsonl(a.kl), read_jsonl(a.perf)
    models = {a.name: a.name, a.compare_name: a.compare_name, a.ref_name: a.ref_name}
    size = dir_size_gb(a.model_dir)
    speed, memory = speed_and_memory(perf, a.name)
    return Template((HERE / "card.md.tmpl").read_text()).substitute(
        name=a.name, variant=a.variant, base_model=a.base_model, base_rev=a.base_rev,
        omlx_commit=a.omlx_commit, machine=a.machine, repo=a.repo, ref_name=a.ref_name,
        compare_name=a.compare_name, size=NM if size is None else f"{size:.1f} GB",
        hadamard_note=" (Hadamard-rotated codes, oMLX only)" if a.hadamard else "",
        memory=memory, speed=speed, compat=compat_table(a.hadamard),
        notes=("\n" + Path(a.notes).read_text().strip() + "\n") if a.notes else "",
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
    p.add_argument("--machine", default="Apple M4 Max, 64 GB")
    p.add_argument("--repo", default="https://github.com/tc3oliver/llm-inference-systems")
    p.add_argument("--hadamard", action="store_true", help="oQh variant: oMLX-only loader")
    for k in ("evals", "kl", "perf"):
        p.add_argument(f"--{k}", nargs="*", default=[])
    p.add_argument("--notes", help="markdown file appended after the run instructions (recipe, local patches)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    Path(a.out).write_text(build(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
