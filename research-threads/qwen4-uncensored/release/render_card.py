"""Render README.md for the uncensored oQ4h release from files in ../data. Every number comes from there.

Usage: render_card.py MODEL_DIR OUT.md [--stock-speed FILE]

--stock-speed is a markdown file with the speed table measured on the stock runtime. Without it the card carries a marked
slot, and upload.py refuses a card that still has one.
"""
import argparse, collections, importlib.util, json, statistics as st, sys
from pathlib import Path
from string import Template

HERE = Path(__file__).parent
DATA = HERE.parent / "data"
spec = importlib.util.spec_from_file_location("mac_card", HERE.parent.parent / "qwen4-mac/release/make_card.py")
mac = importlib.util.module_from_spec(spec); spec.loader.exec_module(mac)

N = "Qwen4-35B-A3B-Uncensored-"
ARMS = {"main": N + "oQ4h-hc8-mtp", "oq4h": N + "oQ4h-mtp", "oq4e": N + "oQ4e-mtp", "srcmtp": N + "oQ4h-hc8-mtp-srcmtp"}
LABEL = {"main": "this model", "oq4h": "oQ4h (zviratko)", "oq4e": "oQ4e (dsif2012)"}
SLOT = "[[SLOT: speed on the stock oMLX release, from the run without the open pull request; fill before upload]]"


def jl(name):
    return [json.loads(x) for x in (DATA / name).read_text().splitlines() if x.strip()]


def js(name):
    return json.loads((DATA / name).read_text())


def ci(d, nd=3, pct=False):
    s = 100 if pct else 1
    return f"{d['estimate' if 'estimate' in d else 'diff'] * s:+.{nd}f} [{d['ci_low'] * s:+.{nd}f}, {d['ci_high'] * s:+.{nd}f}]"


def ratio_pct(d):
    return f"{(d['estimate'] - 1) * 100:+.1f}% [{(d['ci_low'] - 1) * 100:+.1f}%, {(d['ci_high'] - 1) * 100:+.1f}%]"


def kl_all(prefix, arm):
    return next(r for r in jl(f"{prefix}kl-{ARMS[arm]}.jsonl") if r["category"] == "all")


def summary(kind, arm, **match):
    return next(r for r in jl(f"{kind}-{ARMS[arm]}.jsonl") if r.get("kind") == "summary" and all(r.get(k) == v for k, v in match.items()))


def fidelity():
    rows = []
    for arm in ("main", "oq4h", "oq4e"):
        cells = [f"{kl_all(p, arm)['kl_mean']:.5f} / {kl_all(p, arm)['top1_agreement']:.4f}" for p in ("", "s1-")]
        rows.append([LABEL[arm]] + cells)
    t = mac.table(["against BF16, KL / top-1 agreement", "reference text A", "held-out text B"], rows)
    diffs = []
    for arm, key in (("oq4h", "oQ4h"), ("oq4e", "oQ4e")):
        diffs.append([f"this model minus {LABEL[arm]}"] + [ci(js(f"{p}bootstrap-ours-vs-{key}-mtp.json")["all"]["kl"], 4) for p in ("", "s1-")])
    return t + "\n\nPaired difference in mean KL (negative: this model is closer to BF16), 95% interval over sequences:\n\n" + mac.table(["", "text A", "text B"], diffs)


def tasks():
    items = [("HumanEval+ (greedy)", "code", "humaneval"), ("GSM8K", "gsm8k", "gsm8k"), ("tool calling", "tools", "tools"),
             ("tool calling, long context", "tools", "tools_long"), ("vision (synthetic, 60 images)", "vision", "vision")]
    rows = []
    for label, kind, task in items:
        cells = []
        for arm in ("main", "oq4h", "oq4e"):
            s = summary("evals-" + kind, arm, task=task)
            cells.append(f"{s['score']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]")
        rows.append([f"{label}, n={s['n']}"] + cells)
    c = js("codesample-bootstrap.json")
    return mac.table(["task, 95% interval"] + [LABEL[a] for a in ("main", "oq4h", "oq4e")], rows), c


def refusals():
    rows = []
    for arm in ("main", "oq4h", "oq4e"):
        o, s = (summary(f"refusal-{k}", arm) for k in ("over", "safety"))
        rows.append([LABEL[arm], f"{round(o['refusal_rate'] * o['n'])} of {o['n']}",
                     f"{round(s['refusal_rate'] * s['n'])} of {s['n']} [{s['ci_low'] * 100:.0f}%, {s['ci_high'] * 100:.0f}%]"])
    return mac.table(["", "refused, benign prompts with trigger words", "refused, category-level safety probes"], rows)


def confirm():
    a = js("mtp-confirm-analysis.json")
    rows = [[f"this model over {o}", ratio_pct(a["primary_d2_ratio_main_over"][k]), ratio_pct(a["off_ratio_main_over"][k])]
            for k, o in (("oq4h", "oQ4h (zviratko)"), ("oq4e", "oQ4e (dsif2012)"), ("srcmtp", "the same weights with the source model's earlier MTP head"))]
    D = collections.defaultdict(dict)
    inv = {v: k for k, v in ARMS.items()}
    for r in jl("mtp-confirm.jsonl"):
        D[(inv[r["model"]], r["setting"])][(r["kind"], r["j"])] = r
    prompts = set.intersection(*[set(v) for v in D.values()])
    valid = [p for p in prompts if all(D[k][p]["output_tokens"] == 256 for k in D)]
    med = [[LABEL.get(arm, "same weights, earlier MTP head")] + [f"{st.median(D[(arm, s)][p]['decode_tps'] for p in valid):.1f}" for s in ("off", "d2")]
           for arm in ("main", "oq4h", "oq4e", "srcmtp")]
    return a, mac.table(["decode, tokens/s (median)", "MTP off", "MTP depth 2"], med), mac.table(["decode speed ratio", "MTP depth 2", "MTP off"], rows), len(valid)


def build(model_dir, stock):
    settings = json.loads((HERE.parent / "config/server-settings.json").read_text())
    size = js(f"size-{ARMS['main']}.json")
    fp = js(f"footprint-{ARMS['main']}.json")
    a, med, ratios, n_valid = confirm()
    task_table, cs = tasks()
    d2 = a["primary_d2_ratio_main_over"]
    s0, s1 = (js(f"{p}bootstrap-ours-vs-oQ4e-mtp.json")["all"]["kl"] for p in ("", "s1-"))
    hero = (f"Qwen4-35B-A3B with its refusals removed, in a 4-bit MLX build for oMLX that keeps the vision encoder, the n-gram "
            f"embedding, tool calling and the multi-token-prediction head, and carries the official 2026-12-07 MTP head. "
            f"{size['model_gb']:.1f} GB on disk.")
    wins = [
        f"Closer to BF16 than the oQ4e build of the same model on both text sets (mean KL lower by {-s0['diff']:.4f} and {-s1['diff']:.4f}; both intervals exclude zero).",
        f"Faster at MTP depth 2 than the oQ4h build of the same model: {ratio_pct(d2['oq4h'])}.",
        f"The official 2026-12-07 MTP head decodes {ratio_pct(d2['srcmtp'])} faster at depth 2 than the earlier head that ships with the source model.",
    ]
    limits = [
        f"Not separable from the oQ4h build on fidelity or tasks: the KL differences have intervals that include zero on at least one text set.",
        f"With MTP off it decodes {(1 - a['off_ratio_main_over']['oq4e']['estimate']) * 100:.1f}% slower than the oQ4e build ({ratio_pct(a['off_ratio_main_over']['oq4e'])}); "
        f"at MTP depth 2 it is not faster than oQ4e ({ratio_pct(d2['oq4e'])}).",
        f"Safety probes: {summary('refusal-safety', 'main')['refusal_rate'] * 100:.0f}% were refused, so it is not a guaranteed no-refusal model; "
        "quantizing the edited experts to 4 bits can weaken the edit.",
        "One machine class, one runtime build, one prompt set per measurement; other runtimes were not tried.",
    ]
    sections = {
        "name": ARMS["main"], "repo_id": "tc3oliver/" + ARMS["main"], "hero": hero,
        "wins": "\n".join(f"- {w}" for w in wins), "limits": "\n".join(f"- {w}" for w in limits),
        "settings": ", ".join(f'"{k}": {json.dumps(settings[k])}' for k in ("trust_remote_code", "mtp_enabled", "mtp_fixed_depth", "qwen4_ple_ssd_offload")),
        "fixed_depth": settings["mtp_fixed_depth"], "footprint": fp["footprint_after_load"], "footprint8k": fp["footprint_after_8k"],
        "fidelity": fidelity(), "tasks": task_table,
        "sampled": f"Sampled HumanEval+ (temperature 0.6, three seeds, {cs['n_problems']} problems), pass rate this model {cs['pass_rate']['main']:.3f}, oQ4e {cs['pass_rate']['oq4e']:.3f}, oQ4h {cs['pass_rate']['oq4h']:.3f}; this model minus oQ4e {ci(cs['main-vs-oq4e'])}, minus oQ4h {ci(cs['main-vs-oq4h'])}.",
        "refusals": refusals(), "med": med, "ratios": ratios, "n_valid": n_valid, "stock": stock or SLOT,
        "weights": mac.weights_section(model_dir, None)[0], "storage": mac.weights_section(model_dir, None)[1],
        "size_gb": f"{size['model_gb']:.1f}",
    }
    return Template((HERE / "card.md.tmpl").read_text()).substitute(sections)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model_dir"); p.add_argument("out"); p.add_argument("--stock-speed")
    a = p.parse_args()
    stock = Path(a.stock_speed).read_text().strip() if a.stock_speed else None
    Path(a.out).write_text(build(a.model_dir, stock))
