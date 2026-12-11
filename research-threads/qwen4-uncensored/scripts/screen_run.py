"""Stage-1 screening runner (RUNPLAN.md, "Stage-1 screening ..."). Prompts are generated from seeds and never written; records hold numbers only.

    python screen_run.py MODE --arms A B ... --out OUT.jsonl [--seed S] [...]
      kinds        arms x settings x kinds; per visit: apply setting, reload, uncounted warm-up, then the block's prompts one at a time
      identity     greedy token-by-token check of speculative depths against autoregressive on the same checkpoint (see RUNPLAN.md)
      context      one request per (arm, setting, context length, prompt), server caches cleared before each, admission result recorded
      concurrency  C simultaneous requests per (arm, setting, context, C), distinct prompts, per-request and total throughput
Settings: ar (MTP off), d1, d2, d3 (fixed depth). Needs the OMLX_* environment of harness/settings.py and a running server.
Physical footprint of the server process (`footprint -p`, sampled every second) is kept as a peak per request or batch.
Null means the runtime did not report it. A request the server refuses is recorded with its HTTP status and error type, not retried.
"""
import os, argparse, collections, concurrent.futures as cf, json, pathlib, random, re, subprocess, sys, threading, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import httpx  # noqa: E402
import mtp_multiprompt as mp  # noqa: E402
from harness import client as client_mod, mtp_log, server as server_mod, settings as settings_mod  # noqa: E402
from workloads.generator import make_prompt  # noqa: E402

SET = {"ar": mp.SETTINGS["off"], "d1": mp.SETTINGS["d1"], "d2": mp.SETTINGS["d2"],
       "d3": {"mtp_enabled": True, "mtp_adaptive_max_depth": None, "mtp_fixed_depth": 3}}
KINDS = ["code", "prose", "tool_json", "zh"]
EXTRA = {"temperature": 0, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}}
TIE_NATS = 0.05  # RUNPLAN.md: a divergence whose reference top-two logit gap is below this is a near-tie

ZH_A = ["港口", "山谷", "圖書館", "實驗室", "市場", "火車站", "學校", "工廠", "農場", "劇院", "橋梁", "溫室"]
ZH_B = ["清晨", "午後", "深夜", "雨季", "冬天", "週末", "開幕前", "收成後", "停電時", "檢修期間"]
ZH_C = ["整理了舊檔案", "討論了新計畫", "測量了水位", "更換了設備", "記錄了天氣", "培訓了新人員", "修復了屋頂", "盤點了庫存"]
ZH_D = ["並且把結果寫進報告", "同時通知了所有相關單位", "接著安排下一次的會議", "最後確認了每一項數據", "之後將資料交給負責的同事"]
SIMPLIFIED = set("这个们说时为国学开关门问间车书见应发会经现将对给还从两样与没")


def zh_prompt(seed: int, paragraphs: int = 37) -> str:
    r = random.Random(seed); out = []
    for _ in range(paragraphs):
        out.append("".join(f"{r.choice(ZH_B)}，{r.choice(ZH_A)}的人們{r.choice(ZH_C)}，{r.choice(ZH_D)}。" for _ in range(4)))
    text = "\n".join(out) + "\n\n請以相同的語氣用繁體中文繼續寫下去，至少寫四百字。"
    assert not (set(text) & SIMPLIFIED), "simplified character in a Traditional Chinese prompt"
    return text


def make(kind: str, seed: int) -> str:
    mp.LONG = True
    return zh_prompt(seed) if kind == "zh" else mp.prompt(kind, seed)


def long_prompt(kind: str, tokens: int, seed: int) -> str:
    text, _ = make_prompt(tokens, kind=kind, seed=seed, approx=True)
    return text + "\n\nContinue the text above at length, in the same voice, for at least four hundred words."


class Footprint:
    """Peak of `footprint -p PID`, sampled every second in a thread; None if it never read."""
    def __init__(self, pid):
        self.pid, self.peak, self._stop = pid, None, threading.Event()
    def _read(self):
        out = subprocess.run(["footprint", "-p", str(self.pid)], capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", out)
        return float(m.group(1)) * {"KB": 1 / 2**20, "MB": 1 / 1024, "GB": 1}[m.group(2)] if m else None
    def _loop(self):
        while not self._stop.is_set():
            try:
                v = self._read()
                if v is not None and (self.peak is None or v > self.peak): self.peak = v
            except Exception: pass
            self._stop.wait(1.0)
    def __enter__(self):
        self.t = threading.Thread(target=self._loop, daemon=True); self.t.start(); return self
    def __exit__(self, *e):
        self._stop.set(); self.t.join(5)


def server_pid(cfg):
    return (server_mod.read_instance(cfg) or {}).get("pid")


def chat(cfg, model, text, max_tokens, logprobs=False):
    """One streamed request (or a non-streamed one with logprobs). Returns (record, error)."""
    try:
        if logprobs:
            body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "stream": False,
                    "logprobs": True, "top_logprobs": 2, **EXTRA}
            r = httpx.post(f"{cfg.url}/v1/chat/completions", json=body, headers=cfg.headers(), timeout=900)
            if r.status_code != 200: return None, {"status": r.status_code, "type": (r.json().get("error", {}) or {}).get("type") if r.headers.get("content-type", "").startswith("application/json") else None}
            return r.json(), None
        return client_mod.run_chat([{"role": "user", "content": text}], max_tokens, model=model, cfg=cfg, stream=True, extra_body=EXTRA), None
    except httpx.HTTPStatusError as e:
        return None, {"status": e.response.status_code, "type": None}
    except Exception as e:
        return None, {"status": None, "type": type(e).__name__}


def numbers(rec, m=None):
    out = rec.get("output_tokens"); dec = rec.get("decode_s")
    d = {"prompt_tokens": rec.get("prompt_tokens"), "output_tokens": out, "ttft_s": rec.get("ttft_s"), "prefill_s": rec.get("prefill_s"),
         "decode_tps": rec.get("decode_tps"), "tpot_s": dec / (out - 1) if dec and out and out > 1 else None, "e2e_s": rec.get("e2e_s")}
    t = m.timing_ms if m else {}
    d.update({"accepted": m and m.accepted, "drafted": m and m.drafted, "cycles": m and m.cycles, "mtp_tokens": m and m.tokens,
              "backbone_ms": t.get("backbone"), "mtp_ms": t.get("mtp")})
    return d


def die(msg, code=2):
    print("FATAL:", msg, file=sys.stderr, flush=True); sys.exit(code)


def setup(cfg, model, setting):
    server_mod.apply_settings(cfg, {**mp.BASE, **SET[setting]}, model=model)
    r = server_mod.reload_model(cfg, model=model)
    if r.get("load_status") != 200: die(f"load of {model} returned {r.get('load_status')}")
    _, err = chat(cfg, model, make("prose", 1), 16)  # uncounted warm-up after the reload
    if err: die(f"warm-up of {model} failed: {err}")


def check(row):
    """Exit nonzero after the row is written if the request failed (a refused context length is the one expected error)."""
    if os.environ.get("SCREEN_RECORD_ALL_ERRORS") and row.get("mode") == "context": return  # admission test: any refusal or abort is the result
    if row.get("error") and not (row.get("mode") == "context" and row["error"].get("status") in (400, 413, 422, 503, 507)):
        die(f"request failed: {row['error']}", 3)


def run_kinds(a, cfg, out):
    tail = mtp_log.MTPLogTail(cfg.server_log)
    prompts = [(k, j, make(k, a.seed + 100 * KINDS.index(k) + j)) for k in KINDS for j in range(a.per_kind)]
    random.Random(a.seed).shuffle(prompts)
    size = -(-len(prompts) // a.blocks); visits = [(m, s) for m in a.arms for s in a.settings]
    for b in range(a.blocks):
        block = prompts[b * size:(b + 1) * size]; rot = b % len(visits)
        for model, setting in visits[rot:] + visits[:rot]:
            setup(cfg, model, setting)
            for kind, j, text in block:
                tail.mark()
                with Footprint(server_pid(cfg)) as fp:
                    rec, err = chat(cfg, model, text, 256)
                m = tail.collect_one() if rec and setting != "ar" else None
                out.write(json.dumps({"mode": "kinds", "model": model, "setting": setting, "block": b, "kind": kind, "j": j, "error": err,
                                      **(numbers(rec, m) if rec else {}), "footprint_peak_gb": fp.peak, "t": time.time()}) + "\n"); out.flush(); check({"error": err, "mode": "kinds"})


def tokens_of(resp):
    c = resp["choices"][0]["logprobs"]["content"]
    return [(x["token"], x["logprob"], [y["logprob"] for y in x.get("top_logprobs", [])]) for x in c]


def run_identity(a, cfg, out):
    prompts = [(k, j, make(k, a.seed + 100 * KINDS.index(k) + j)) for k in KINDS for j in range(a.per_kind)]
    for model in a.arms:
        ref = {}
        plan = [("ar_a", "ar", True), ("ar_b", "ar", False), ("ar_c", "ar", True)] + [(f"d{d}", f"d{d}", True) for d in (1, 2, 3)]
        for label, setting, reload in plan:
            if reload: setup(cfg, model, setting)
            for kind, j, text in prompts:
                resp, err = chat(cfg, model, text, 128, logprobs=True)
                row = {"mode": "identity", "model": model, "label": label, "kind": kind, "j": j, "error": err}
                if resp and resp["choices"][0].get("logprobs"):
                    toks = tokens_of(resp); row["n"] = len(toks)
                    if label == "ar_a": ref[(kind, j)] = toks
                    else:
                        r = ref[(kind, j)]; k = next((i for i in range(min(len(r), len(toks))) if r[i][0] != toks[i][0]), None)
                        row["match_len"] = min(len(r), len(toks)) if k is None else k
                        row["class"] = "identical" if k is None and len(r) == len(toks) else "different_length" if k is None else "diverges"
                        if k is not None:
                            gap = r[k][2][0] - r[k][2][1] if len(r[k][2]) > 1 else None
                            row.update({"ref_gap_nats": gap, "near_tie": gap is not None and gap < TIE_NATS,
                                        "ref_n": len(r)})
                else:
                    row["class"] = "no_logprobs" if resp else "error"
                out.write(json.dumps(row) + "\n"); out.flush()
                if row.get("class") == "error" or (row.get("class") == "no_logprobs" and label.startswith("ar")): die(f"no usable reference output: {row}", 3)


def real_prompt(cfg, model, kind, tokens, seed):
    """A prompt whose token count under the model's own tokenizer is within 0.4% of `tokens` (the server adds about 40 for the template)."""
    from workloads.generator import token_counter
    count, ok = token_counter(str(cfg.model_dir / model))
    assert ok, "no real tokenizer"
    text, _ = make_prompt(tokens, kind=kind, seed=seed, model_dir=str(cfg.model_dir / model), count_fn=count, approx=False, tolerance=0.004)
    return text + "\n\nContinue the text above at length, in the same voice, for at least four hundred words."


def run_context(a, cfg, out):
    for model in a.arms:
        for setting in a.settings:
            setup(cfg, model, setting)
            for ctx in a.contexts:
                for j in range(a.per_cell):
                    kind = a.kinds[j % len(a.kinds)]
                    server_mod.clear_caches(cfg)
                    text = real_prompt(cfg, model, kind, ctx, a.seed + 1000 * ctx // 1024 + j) if a.real_tokens else long_prompt(kind, ctx, a.seed + 1000 * ctx // 1024 + j)
                    with Footprint(server_pid(cfg)) as fp:
                        rec, err = chat(cfg, model, text, 256)
                    out.write(json.dumps({"mode": "context", "model": model, "setting": setting, "context": ctx, "kind": kind, "j": j, "error": err,
                                          **(numbers(rec) if rec else {}), "footprint_peak_gb": fp.peak, "t": time.time()}) + "\n"); out.flush(); check({"error": err, "mode": "context"})
                    if err and (os.environ.get("SCREEN_RECORD_ALL_ERRORS") or err.get("status") in (400, 413, 422, 503, 507)): break  # the server refused this length; longer ones are not forced


def run_concurrency(a, cfg, out):
    for model in a.arms:
        for setting in a.settings:
            setup(cfg, model, setting)
            for ctx in a.contexts:
                for c in a.concurrency:
                    for rep in range(a.per_cell):
                        server_mod.clear_caches(cfg)
                        texts = [long_prompt("prose", ctx, a.seed + 1000 * ctx // 1024 + 17 * c + 100 * rep + i) for i in range(c)]
                        t0 = time.monotonic()
                        with Footprint(server_pid(cfg)) as fp, cf.ThreadPoolExecutor(c) as ex:
                            res = list(ex.map(lambda t: chat(cfg, model, t, 256), texts))
                        wall = time.monotonic() - t0
                        recs = [numbers(r) if r else {"error": e} for r, e in res]
                        toks = sum(x.get("output_tokens") or 0 for x in recs)
                        out.write(json.dumps({"mode": "concurrency", "model": model, "setting": setting, "context": ctx, "concurrency": c, "rep": rep,
                                              "requests": recs, "wall_s": wall, "total_output_tokens": toks, "total_tps": toks / wall,
                                              "footprint_peak_gb": fp.peak, "t": time.time()}) + "\n"); out.flush()
                        for x in recs: check({"error": x.get("error"), "mode": "concurrency"})


def main():
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["kinds", "identity", "context", "concurrency"])
    p.add_argument("--arms", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--settings", nargs="+", default=["ar", "d2"], choices=list(SET)); p.add_argument("--seed", type=int, required=True)
    p.add_argument("--per-kind", type=int, default=8); p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--contexts", nargs="+", type=int, default=[1024]); p.add_argument("--per-cell", type=int, default=3)
    p.add_argument("--real-tokens", action="store_true"); p.add_argument("--kinds", nargs="+", default=["code", "prose"]); p.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4, 8])
    a = p.parse_args(); cfg = settings_mod.load()
    with open(a.out, "a") as out:
        {"kinds": run_kinds, "identity": run_identity, "context": run_context, "concurrency": run_concurrency}[a.mode](a, cfg, out)


if __name__ == "__main__":
    main()
