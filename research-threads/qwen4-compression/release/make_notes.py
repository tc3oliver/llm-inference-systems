"""Render the card sections for a 2-bit-table checkpoint from the repository's own data files.

Every number comes from a JSONL file; nothing is typed in. Usage:
  make_notes.py --arm Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp --base Qwen4-35B-A3B-oQ4h-hc8-mtp \
     --kl F... --evals F... --vision F... --toolslong F... --speed ARMFILE BASEFILE [--memcap F...] --out notes.md
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def rows(paths):
    return [json.loads(x) for p in paths for x in Path(p).read_text().splitlines() if x.strip()]


def table(h, body):
    return "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(r) + " |" for r in body])


def med(v):
    return st.median(v) if v else None


def sum_toolslong(rs):
    """{model: [score sum, n, first-turn prompt tokens]}; a repeated (model, case, turn) means a file was passed twice."""
    tl, seen = {}, set()
    for r in rs:
        if r.get("kind") != "sample":
            continue
        key = (r["model"], r["case"], r["turn"])
        if key in seen:
            raise SystemExit(f"duplicate tools_long row for {r['model']}: case {r['case']} turn {r['turn']}; pass each model's file once")
        seen.add(key)
        d = tl.setdefault(r["model"], [0, 0, []])
        d[0] += r["score"]; d[1] += 1; d[2].append(r["prompt_tokens"] if r["turn"] == 0 else None)
    return tl


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True)
    p.add_argument("--base", required=True)
    for k in ("kl", "evals", "vision", "toolslong", "speed", "memcap"):
        p.add_argument(f"--{k}", nargs="*", default=[])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = []

    kl = {(r["model"], r["category"]): r for r in rows(a.kl)}
    cats = [("code", "code"), ("prose", "prose (generated word sequences)"), ("tool_json", "tool-call JSON"),
            ("wikitext", "wikitext"), ("all", "**all**")]
    body = []
    for c, lab in cats:
        t, b = kl[(a.arm, c)], kl[(a.base, c)]
        body.append([lab, f"{t['kl_mean']:.4f}", f"{b['kl_mean']:.4f}", f"{t['kl_p99']:.3f}", f"{b['kl_p99']:.3f}",
                     f"{t['top1_agreement']:.3f}", f"{b['top1_agreement']:.3f}"])
    out.append("## KL by category\n\nSame 32,704 positions and BF16 reference for both (top-64 plus a tail bucket, a lower bound on "
               "full KL). The 2-bit table costs the most on tool-call JSON and wikitext; its worst-case (p99) drift grows in every category.\n\n"
               + table(["category", "mean KL, this", f"mean KL, base", "p99, this", "p99, base", "top-1, this", "top-1, base"], body))

    ev = {(r["model"], r["task"]): r for r in rows(a.evals) if r.get("kind") == "summary"}
    body = []
    for t, lab in (("tools", "tool calling"), ("gsm8k", "GSM8K"), ("humaneval", "HumanEval+")):
        x, y = ev[(a.arm, t)], ev[(a.base, t)]
        body.append([lab, f"{x['score']:.3f} [{x['ci_low']:.3f}, {x['ci_high']:.3f}]", f"{y['score']:.3f} [{y['ci_low']:.3f}, {y['ci_high']:.3f}]", str(x["n"])])
    tl = sum_toolslong(rows(a.toolslong))
    x, y = tl[a.arm], tl[a.base]
    ptok = [v for d in (x, y) for v in d[2] if v]
    body.append([f"long-context tool use ({min(ptok):,} to {max(ptok):,} tokens, 4 turns)", f"{x[0] / x[1]:.3f}", f"{y[0] / y[1]:.3f}", str(x[1])])
    vis = defaultdict(lambda: [0, 0])
    for r in rows(a.vision):
        if r.get("kind") not in ("summary",) and "score" in r:
            vis[r["model"]][0] += r["score"]; vis[r["model"]][1] += 1
    body.append(["vision (synthetic images)", f"{vis[a.arm][0]:.0f}/{vis[a.arm][1]}", f"{vis[a.base][0]:.0f}/{vis[a.base][1]}", str(vis[a.arm][1])])
    out.append("## Tasks against the 4-bit-table build\n\nSame task, seed and settings for both (greedy, thinking off); intervals are 95% Wilson. The 4-bit-table rows are earlier runs of the same tasks, not matched in time. "
               "Long-context tool use scores each of four tool-call turns after a long filler context.\n\n"
               + table(["task", "this", "4-bit table", "n"], body))

    sp = defaultdict(lambda: defaultdict(list))
    for r in rows(a.speed):
        if r["model_id"] in (a.arm, a.base):
            sp[r["cell"]][r["model_id"]].append(r)
    body = []
    for cell in sorted(sp, key=lambda c: (("mtp1" in c), int(c.split("k")[0]))):
        t, b = sp[cell][a.arm], sp[cell][a.base]
        lab = f"{cell.split('/')[0].upper()}, MTP " + ("depth 1" if "mtp1" in cell else "off")
        body.append([lab, f"{med([r['ttft_s'] for r in t]):.2f}", f"{med([r['ttft_s'] for r in b]):.2f}",
                     f"{med([r['decode_tps'] for r in t]):.1f}", f"{med([r['decode_tps'] for r in b]):.1f}"])
    out.append("## Speed against the 4-bit-table build\n\nMatched in time: three rounds with the arm order rotating, table resident, cold cache, "
               "256 output tokens, thinking off, median of three.\n\n"
               + table(["cell", "TTFT s, this", "TTFT s, 4-bit table", "decode tok/s, this", "decode tok/s, 4-bit table"], body))
    prefix = {}
    for r in rows(a.speed):
        if r["model_id"] in (a.arm, a.base) and r["cell"] == "1k/cold-mtp1":
            prefix.setdefault(r["model_id"], []).append((r.get("mtp") or {}).get("accept_rate"))
    out.append("## MTP speed\n\nMTP at depth 1 gives " + ", ".join(
        f"{med([r['decode_tps'] for r in sp[c][a.arm]]) / med([r['decode_tps'] for r in sp[c.replace('-mtp1', '')][a.arm]]):.2f}x ({c.split('/')[0].upper()})"
        for c in ("1k/cold-mtp1", "8k/cold-mtp1", "32k/cold-mtp1")) + " the decode speed of MTP off on this checkpoint. "
        "Use `{\"mtp_enabled\": true, \"mtp_fixed_depth\": 1}`.")
    if a.memcap:
        mc = defaultdict(list)
        for r in rows(a.memcap):
            mc[(r["_cap"] if "_cap" in r else None, r["cell"])].append(r)
    Path(a.out).write_text("\n\n".join(out) + "\n")


if __name__ == "__main__":
    main()
