"""DFlash2 correctness check and speed screen (dflash-plan.md). Prompts are generated and never written; records hold numbers and classes only.

    python dflash_run.py check --model M --draft DIR --out OUT.jsonl [--subset basic,stop,image,concurrent,long]
    python dflash_run.py speed --models M [M ...] --out OUT.jsonl [--block 0] [--blocks 3] [--per-kind 4]

Needs the OMLX_* environment of harness/settings.py (own port, own key, binary of the runtime under test). The script starts the server,
runs, and stops it, so run it as one locked command. Token sequences come from per-token logprobs and live in memory only.
"""
import argparse, base64, concurrent.futures as cf, io, json, pathlib, random, sys, time

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from harness import client as client_mod, mtp_log, server as server_mod, settings as settings_mod  # noqa: E402
from workloads.generator import make_prompt  # noqa: E402

BASE = {"trust_remote_code": True, "specprefill_enabled": False, "qwen4_ple_ssd_offload": False}
AR = {"mtp_enabled": False, "mtp_adaptive_max_depth": None, "mtp_fixed_depth": None, "dflash_enabled": False}
DEPTH = lambda d: {"mtp_enabled": True, "mtp_adaptive_max_depth": None, "mtp_fixed_depth": d, "dflash_enabled": False}
TIE_NATS = 0.05
KINDS = ["code", "prose", "zh_tw", "tool_json"]
WORDS = ["alder", "birch", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kestrel", "lumen"]
ZH = {"subj": ["港口的管理員", "山上的茶農", "圖書館的館員", "老街的鐘錶匠", "海邊的燈塔守", "市場的魚販", "鐵道的維修員", "學校的園丁"],
      "place": ["清晨的碼頭", "雨後的山路", "安靜的閱覽室", "熱鬧的夜市", "狹窄的巷弄", "寬闊的河堤", "老舊的車站", "開滿花的庭院"],
      "obj": ["一本舊筆記", "一把生鏽的鑰匙", "一張泛黃的地圖", "一封沒有署名的信", "一盞會閃爍的燈", "一個空的木箱"]}


def zh_tw(seed: int) -> str:
    r = random.Random(seed)
    lines = [f"{r.choice(ZH['subj'])}在{r.choice(ZH['place'])}發現了{r.choice(ZH['obj'])}，他覺得這件事應該記錄下來。" for _ in range(16)]
    return "\n".join(lines) + "\n\n請以繁體中文接著寫一篇至少六百字的短文，描述接下來發生的事，文字要流暢自然。"


def tool_json(seed: int) -> str:
    r = random.Random(seed)
    rows = [json.dumps({"id": r.randint(1000, 9999), "name": f"{r.choice(WORDS)}_{r.choice(WORDS)}", "status": r.choice(["open", "closed", "pending"]),
                        "tags": r.sample(WORDS, 3), "metrics": {"count": r.randint(0, 500), "ratio": round(r.random(), 3)}}) for _ in range(24)]
    return "\n".join(rows) + "\n\nContinue the list with at least forty more records in exactly the same format. Output JSON lines only."


def prompt(kind: str, seed: int, tokens: int = 1024) -> str:
    if kind == "code":
        return make_prompt(tokens, kind="code", seed=seed, approx=True)[0] + "\n\nContinue the module above. Write many more functions in the same style, each with a one-line docstring. Output code only."
    if kind == "prose":
        return make_prompt(tokens, kind="prose", seed=seed, approx=True)[0] + "\n\nContinue the text above at length, in the same voice, for at least four hundred words."
    return zh_tw(seed) if kind == "zh_tw" else tool_json(seed)


TOOLS = [{"type": "function", "function": {"name": "get_record", "description": "Fetch one record by id.",
          "parameters": {"type": "object", "properties": {"id": {"type": "integer"}, "fields": {"type": "array", "items": {"type": "string"}}}, "required": ["id"]}}},
         {"type": "function", "function": {"name": "search_records", "description": "Search records by tag and status.",
          "parameters": {"type": "object", "properties": {"tag": {"type": "string"}, "status": {"type": "string", "enum": ["open", "closed", "pending"]}}, "required": ["tag"]}}}]


def tool_request(seed: int) -> dict:
    r = random.Random(seed)
    return {"messages": [{"role": "user", "content": f"Find every open record tagged {r.choice(WORDS)} and then fetch record {r.randint(1000, 9999)} with its name and tags."}], "tools": TOOLS}


def image_b64(seed: int) -> str:
    from PIL import Image, ImageDraw
    r = random.Random(seed); img = Image.new("RGB", (448, 448), (r.randint(0, 255),) * 3); d = ImageDraw.Draw(img)
    for _ in range(6):
        x, y = r.randint(0, 300), r.randint(0, 300)
        d.rectangle([x, y, x + r.randint(40, 140), y + r.randint(40, 140)], fill=tuple(r.randint(0, 255) for _ in range(3)))
    buf = io.BytesIO(); img.save(buf, "PNG"); return base64.b64encode(buf.getvalue()).decode()


def chat(cfg, model, messages, max_tokens, extra=None, timeout=900.0):
    """One non-streamed greedy request with per-token logprobs; returns the parsed pieces, nothing is written."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 7, "logprobs": True, "top_logprobs": 2,
            "chat_template_kwargs": {"enable_thinking": False}, **(extra or {})}
    t = time.monotonic()
    resp = httpx.post(f"{cfg.url}/v1/chat/completions", json=body, headers=cfg.headers(), timeout=timeout)
    resp.raise_for_status()
    p = resp.json(); ch = p["choices"][0]
    content = (ch.get("logprobs") or {}).get("content") or []
    toks = [(c["token"], c["logprob"], [x["logprob"] for x in c.get("top_logprobs", [])]) for c in content]
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in (ch["message"].get("tool_calls") or [])]
    return {"toks": toks, "finish": ch.get("finish_reason"), "calls": calls, "usage": p.get("usage") or {}, "e2e": time.monotonic() - t,
            "chars": len(ch["message"].get("content") or "")}


def compare(a: dict, b: dict) -> dict:
    """a = autoregressive reference, b = candidate. Class per the predeclared rule."""
    ta, tb = a["toks"], b["toks"]; n = min(len(ta), len(tb)); m = 0
    while m < n and ta[m][0] == tb[m][0]:
        m += 1
    same_tokens = m == len(ta) == len(tb)
    out = {"ref_len": len(ta), "cand_len": len(tb), "match_len": m, "finish_ref": a["finish"], "finish_cand": b["finish"],
           "calls_equal": a["calls"] == b["calls"], "gap": None}
    if same_tokens and a["finish"] == b["finish"] and a["calls"] == b["calls"]:
        out["class"] = "identical"
    elif m < n and len(ta[m][2]) == 2:
        out["gap"] = ta[m][2][0] - ta[m][2][1]
        out["class"] = "tie" if out["gap"] <= TIE_NATS and a["finish"] == b["finish"] and a["calls"] == b["calls"] else "defect_candidate"
    else:
        out["class"] = "defect_candidate"  # ended early or late, or finish reason / tool call differs without a token divergence
    return out


def set_mode(cfg, model, mode, draft=None, **extra):
    vals = {**BASE, **mode}
    if mode.get("dflash_enabled"):
        vals.update({"dflash_draft_model": draft, **extra})
    server_mod.apply_settings(cfg, vals, model=model)
    server_mod.reload_model(cfg, model=model)
    chat(cfg, model, [{"role": "user", "content": "Say ok."}], 8)  # uncounted warm-up after the reload


def cases(subset: set, per_kind: int, seed: int):
    out = []
    if "basic" in subset:
        for k in KINDS:
            for j in range(per_kind):
                out.append((f"basic/{k}", j, [{"role": "user", "content": prompt(k, seed + 100 * KINDS.index(k) + j)}], {}, 256 if k != "tool_json" else 512))
        for j in range(per_kind):
            q = tool_request(seed + 700 + j); out.append(("basic/tool_call", j, q["messages"], {"tools": q["tools"]}, 256))
    if "stop" in subset:
        for j in range(3):
            out.append(("stop/string", j, [{"role": "user", "content": prompt("prose", seed + 800 + j)}], {"stop": ["\n\n"]}, 256))
    if "image" in subset:
        for j in range(2):
            msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64(seed + j)}},
                                                {"type": "text", "text": "Describe the colours and shapes in this picture in detail."}]}]
            out.append(("image", j, msg, {}, 256))
    if "long" in subset:
        for j, toks in enumerate((8192, 32768)):
            out.append((f"long/{toks}", 0, [{"role": "user", "content": prompt("code", seed + 900 + j, toks)}], {}, 128))
    return out


def check(a, cfg, out):
    model = a.model; subset = set(a.subset.split(","))
    cs = cases(subset - {"concurrent"}, a.per_kind, a.seed)
    allc = cases({"basic"}, a.per_kind, a.seed)
    rec = lambda **kw: (out.write(json.dumps({"model": model, "t": time.time(), **kw}) + "\n"), out.flush())
    set_mode(cfg, model, AR)
    ref = [chat(cfg, model, m, mt, ex) for _, _, m, ex, mt in cs]
    ref2 = [chat(cfg, model, m, mt, ex) for _, _, m, ex, mt in cs]  # control: autoregressive against itself
    for (kind, j, *_), x, y in zip(cs, ref, ref2):
        rec(pair="ar-vs-ar", kind=kind, j=j, **compare(x, y))
    base = [(m, ex) for kind, _, m, ex, _ in allc if kind == "basic/code"][:2] + [(m, ex) for kind, _, m, ex, _ in allc if kind == "basic/zh_tw"][:2]
    base += [(m, ex) for kind, _, m, ex, _ in allc if kind == "basic/tool_call"][:2] + [(m, ex) for kind, _, m, ex, _ in allc if kind == "basic/prose"][:2]
    widths = {2: [0, 2], 4: [0, 2, 4, 6]}  # request indexes of each width; the concurrent arms run these at once
    def run_conc(idx):
        with cf.ThreadPoolExecutor(len(idx)) as ex_:
            return list(ex_.map(lambda i: chat(cfg, model, base[i][0], 256, base[i][1]), idx))
    solo = [chat(cfg, model, m, 256, ex) for m, ex in base] if "concurrent" in subset else []
    ar_conc = {}
    if "concurrent" in subset:
        for w, idx in widths.items():
            ar_conc[w] = [run_conc(idx), run_conc(idx)]
            for i, x, y, z in zip(idx, ar_conc[w][0], ar_conc[w][1], [solo[i] for i in idx]):
                rec(pair=f"ar-conc{w}-vs-ar-conc{w}", kind="concurrent", j=i, **compare(x, y))  # control: same width, repeated
                rec(pair=f"ar-solo-vs-ar-conc{w}", kind="concurrent", j=i, **compare(z, x))
    modes = {"dflash": {"mtp_enabled": False, "dflash_enabled": True}, "d1": DEPTH(1), "d2": DEPTH(2), "d3": DEPTH(3)}
    for name in a.vs.split(","):
        set_mode(cfg, model, modes[name], draft=a.draft if name == "dflash" else None)
        stats = server_mod.get_settings(cfg, model=model)
        rec(pair="settings", arm=name, dflash_enabled=stats.get("dflash_enabled"), mtp_enabled=stats.get("mtp_enabled"))
        tail = mtp_log.MTPLogTail(cfg.server_log)
        for (kind, j, m, exb, mt), r0 in zip(cs, ref):
            tail.mark()
            d = chat(cfg, model, m, mt, exb)
            lg = tail.collect(); lg = lg[-1] if lg else None
            rec(pair="ar-vs-" + name, kind=kind, j=j, cycles=lg and lg.cycles, accepted=lg and lg.accepted, drafted=lg and lg.drafted,
                timing_ms=lg and lg.timing_ms, **compare(r0, d))
    if "dflash" not in a.vs.split(","):
        return
    set_mode(cfg, model, modes["dflash"], draft=a.draft)
    if "concurrent" in subset:
        for w, idx in widths.items():
            for i, g in zip(idx, run_conc(idx)):
                rec(pair=f"ar-conc{w}-vs-dflash-conc{w}", kind="concurrent", j=i, **compare(ar_conc[w][0][idx.index(i)], g))
                rec(pair=f"ar-solo-vs-dflash-conc{w}", kind="concurrent", j=i, **compare(solo[i], g))

def speed_prompts(per_kind, seed):
    return [(k, j, prompt(k, seed + 100 * KINDS.index(k) + j)) for k in KINDS for j in range(per_kind)]


def speed(a, cfg, out, proc_pid):
    prompts = speed_prompts(a.per_kind, a.seed); random.Random(a.seed).shuffle(prompts)
    size = -(-len(prompts) // a.blocks)
    arms = [("ar", AR, None)] + [(f"d{d}", DEPTH(d), None) for d in (1, 2, 3)] + [("dflash", {"mtp_enabled": False, "dflash_enabled": True}, a.draft)]
    for b in range(a.blocks):
        if a.only_block is not None and b != a.only_block:
            continue
        block = prompts[b * size:(b + 1) * size]
        visits = [(m, arm) for m in a.models for arm in arms]; rot = (b * 3) % len(visits); visits = visits[rot:] + visits[:rot]
        for model, (name, mode, draft) in visits:
            set_mode(cfg, model, mode, draft=draft)
            peak = server_mod.PeakSampler(lambda: server_mod.process_rss_gb(proc_pid)); peak.__enter__()
            tail = mtp_log.MTPLogTail(cfg.server_log)
            for kind, j, text in block:
                tail.mark()
                rec = client_mod.run_chat([{"role": "user", "content": text}], 256, model=model, cfg=cfg, stream=True,
                                          extra_body={"temperature": 0, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}})
                m = tail.collect() if name != "ar" else []
                m = m[-1] if m else None
                out.write(json.dumps({"model": model, "arm": name, "block": b, "kind": kind, "j": j, **{k: rec.get(k) for k in (
                    "prompt_tokens", "output_tokens", "ttft_s", "decode_tps", "e2e_s")},
                    "cycles": m and m.cycles, "accepted": m and m.accepted, "drafted": m and m.drafted, "mtp_tokens": m and m.tokens,
                    "timing_ms": m and m.timing_ms, "depth_accepted": m and m.depth_accepted, "depth_drafted": m and m.depth_drafted,
                    "usage": rec.get("raw_usage"),
                    "t": time.time()}) + "\n"); out.flush()
            peak.__exit__(None, None, None)
            out.write(json.dumps({"model": model, "arm": name, "block": b, "peak_rss_gb": peak.peak, "t": time.time()}) + "\n"); out.flush()


def footprint(pid):
    """Physical footprint of the server process in GB from macOS `footprint`, or None."""
    import re, subprocess
    try:
        text = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", text)
    return float(m[1]) * {"KB": 1 / 1024 ** 2, "MB": 1 / 1024, "GB": 1.0}[m[2]] if m else None


def memory(a, cfg, out, pid):
    """Footprint after load and three 1K-prompt requests, per model and arm; the draft's cost is the DFlash arm minus the autoregressive arm."""
    for model in a.models:
        for name, mode, draft in [("ar", AR, None), ("d2", DEPTH(2), None), ("dflash", {"mtp_enabled": False, "dflash_enabled": True}, a.draft)]:
            set_mode(cfg, model, mode, draft=draft)
            for j in range(3):
                chat(cfg, model, [{"role": "user", "content": prompt("code", a.seed + j)}], 64)
            out.write(json.dumps({"model": model, "arm": name, "footprint_gb": footprint(pid), "rss_gb": server_mod.process_rss_gb(pid), "t": time.time()}) + "\n"); out.flush()


def main():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["check", "speed", "memory"]); p.add_argument("--model"); p.add_argument("--models", nargs="+")
    p.add_argument("--draft"); p.add_argument("--out", required=True); p.add_argument("--subset", default="basic")
    p.add_argument("--per-kind", type=int, default=4); p.add_argument("--blocks", type=int, default=3); p.add_argument("--only-block", type=int)
    p.add_argument("--seed", type=int, default=1200); p.add_argument("--vs", default="dflash")
    a = p.parse_args()
    cfg = settings_mod.load()
    inst = server_mod.start(cfg)
    try:
        with open(a.out, "a") as out:
            if a.stage == "check":
                check(a, cfg, out)
            elif a.stage == "memory":
                memory(a, cfg, out, inst.get("pid"))
            else:
                speed(a, cfg, out, inst.get("pid"))
    finally:
        server_mod.stop(cfg)


if __name__ == "__main__":
    main()
