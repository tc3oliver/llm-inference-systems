"""Grade gdn-uniform.md against its predeclared rule.

    python grade_gdn_uniform.py RAW_DIR KL_DIR [TAG]   # data/raw/gdn-uniform  data/quality  [ple2]

Gate: from RAW_DIR/probe.log, per server start, decode/verify plans built with plan=1 and in_qmv=1,
and the last cumulative none-lookup counts. Speed: median decode tok/s per arm and cell and
ratio to base; in MTP-on cells also median ms per MTP cycle (decode_s / cycles) and base/arm.
KL: same-session mean KL ratio to base.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

TOK, CYC, MTP_OFF_FLOOR, KL_MAX, SPREAD = 1.03, 1.03, 0.99, 1.05, 0.03


def rows(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def gate(log):
    starts, cur = [], None
    for line in Path(log).read_text().splitlines():
        if "wrapped" in line:
            cur = {"decode": set(), "verify": set(), "bad": 0, "last": ""}
            starts.append(cur)
        elif "gdn_plan" in line and cur is not None:
            m = re.search(r"kind=(\w+) layer=(\d+) plan=(\d)( in_qmv=(\S+))?", line)
            kind, layer, plan, inq = m.group(1), m.group(2), m.group(3), m.group(5)
            if plan == "1" and (kind == "verify" or inq == "1"):
                cur[kind].add(layer)
            else:
                cur["bad"] += 1
        elif "gdn_calls" in line and cur is not None:
            cur["last"] = line.split("gdn_calls", 1)[1].strip()
    return starts


def main(raw_dir, kl_dir, tag=""):
    raw_dir, kl_dir = Path(raw_dir), Path(kl_dir)
    pre = "Qwen4-35B-A3B-oQ3.5h-hc8" + (f"-{tag}" if tag else "")
    arms = {"base": "", "u5": "-u5", "u3": "-u3"}
    print("gate, one line per server start: decode layers ok, verify layers ok, rejected builds, last counts")
    for i, s in enumerate(gate(raw_dir / "probe.log")):
        # layer ids are per module object, so a reload (MTP off -> on) builds a second set of 30
        print(f"  start {i}: accepted builds decode {len(s['decode'])} verify {len(s['verify'])} (30 layers per load), "
              f"rejected {s['bad']} | {s['last']}")

    kfile = "kl-gdnuniform-" + pre.replace("Qwen4-35B-A3B-", "")
    kl = {a: next(r for r in rows(kl_dir / f"{kfile}{sfx}.jsonl") if r["category"] == "all") for a, sfx in arms.items()}
    for a, r in kl.items():
        print(f"KL {a}: {r['kl_mean']:.5f} top1 {r['top1_agreement']:.4f} ratio {r['kl_mean'] / kl['base']['kl_mean']:.3f}")

    data = {}
    for a, sfx in arms.items():
        cells = {}
        for r in rows(raw_dir / f"raw-{pre}{sfx}-mtp.jsonl"):
            if r.get("decode_tps") is None or r["run_id"].endswith("/summary"):
                continue
            c = cells.setdefault(r["cell"], {"tps": [], "cyc": [], "acc": []})
            c["tps"].append(r["decode_tps"])
            if r["mtp"].get("cycles"):
                c["cyc"].append(1000 * r["decode_s"] / r["mtp"]["cycles"])
                c["acc"].append(r["mtp"]["accept_rate"])
        data[a] = cells
    cells = sorted(data["base"])

    def spread(v):
        m = st.median(v)
        return max(abs(x - m) for x in v) / m

    noisy = {c: any(spread(data[a][c]["tps"]) > SPREAD for a in data) for c in cells}
    for a in data:
        out = []
        for c in cells:
            d = data[a][c]
            s = f"{c} {st.median(d['tps']):.1f} (±{spread(d['tps']):.1%})"
            if d["cyc"]:
                s += f" cyc {st.median(d['cyc']):.2f} ms acc {st.median(d['acc']):.3f}"
            out.append(s)
        print(a, "; ".join(out))
    print("noisy:", [c for c in cells if noisy[c]] or "none")

    for a in ("u5", "u3"):
        ok, notes = True, []
        tok_ok = cyc_ok = True
        for c in cells:
            b, x = data["base"][c], data[a][c]
            r = st.median(x["tps"]) / st.median(b["tps"])
            edge = min(x["tps"]) / max(b["tps"])
            if c.startswith("mtp1"):
                cr = st.median(b["cyc"]) / st.median(x["cyc"])
                tok_ok &= r >= TOK and (not noisy[c] or edge >= TOK)
                cyc_ok &= cr >= CYC
                notes.append(f"{c} tok {r:.3f} (edge {edge:.3f}) cyc {cr:.3f}")
            else:
                ok &= r >= MTP_OFF_FLOOR
                notes.append(f"{c} tok {r:.3f}")
        kl_ok = kl[a]["kl_mean"] <= KL_MAX * kl["base"]["kl_mean"]
        if ok and kl_ok and tok_ok and cyc_ok:
            v = "positive"
        elif ok and kl_ok and tok_ok:
            v = "positive, not from fusion"
        else:
            v = "negative"
        print(f"{a}: {v} | KL {'ok' if kl_ok else 'fail'}, MTP-off floor {'ok' if ok else 'fail'}, "
              f"MTP-on tok {'ok' if tok_ok else 'fail'}, per-cycle {'ok' if cyc_ok else 'fail'} | " + "; ".join(notes))


if __name__ == "__main__":
    main(*sys.argv[1:4])
