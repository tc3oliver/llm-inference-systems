"""Multi-tenant streaming load generator for an oMLX server.

One invocation runs one scenario from a YAML file and appends JSON lines to --out:
  record_type=env      once: server/host facts
  record_type=request  one per request (nullable metrics, never 0 for unmeasured)
  record_type=sample   resource samples while the run was live
  record_type=summary  one per run: percentiles, aggregate tok/s, SLO goodput, peaks
Prompts are generated from a seed in memory (workloads/generator.py) and are
never written to disk; completion text is held only to extend agent sessions.

  python loadgen.py --scenarios scenarios.yaml --scenario mix-128k+3x8k \
      --out results/raw/x.jsonl --run-id r1 --url http://127.0.0.1:18000 \
      --model-dir <dir with tokenizer> --api-key-file <file> [--pid N] [--ssd-dir D]
"""
from __future__ import annotations

import argparse, asyncio, signal, zlib, json, os, pathlib, random, statistics, subprocess, sys, threading, time

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import httpx, yaml  # noqa: E402
from harness import client as hc  # noqa: E402
from harness import mtp_log, server as hs  # noqa: E402
from workloads import generator as gen  # noqa: E402

BLOCK = 8192  # long prompts are concatenated 8K blocks: make_prompt is quadratic in length
INSTR = "Summarize the key points above in about {n} words."
_cache: dict = {}
STATS = {}  # {"url","headers"} for the admin stats endpoint, set once the server is known
SCALE = [1.0]  # server tokens per generator token; set by calibrate() because the Qwen4 tokenizer is not loadable here


CORPUS_CHARS_PER_TOKEN = {"code": 3.0, "en": 4.2, "zh": 1.6}  # estimates; server usage records the real count
_corpus: dict = {}


def corpus_window(name: str, tokens: int, seed: int) -> str:
    """Real text (BENCH_CORPUS_DIR/<name>.txt) window of ~tokens tokens at a seeded line-aligned offset."""
    if name not in _corpus:
        _corpus[name] = (pathlib.Path(os.environ["BENCH_CORPUS_DIR"]) / f"{name}.txt").read_text(encoding="utf-8")
    text, n = _corpus[name], int(tokens * CORPUS_CHARS_PER_TOKEN[name])
    start = random.Random(seed).randrange(0, max(len(text) - n, 1))
    start = text.rfind("\n", 0, start) + 1
    return text[start:start + n]


def blocks(tokens: int, seed: int, kind: str, count_fn, approx) -> str:
    """Text of ~tokens tokens built from seeded blocks; same (tokens, seed) -> same text."""
    if kind.startswith("corpus-"):
        return corpus_window(kind[7:], tokens, seed)
    key = (tokens, seed, kind, SCALE[0])
    if key not in _cache:
        parts, left, i = [], tokens, 0
        while left > 0:
            n = min(BLOCK, left)
            parts.append(gen.make_prompt(max(int(n / SCALE[0]), 1), kind=kind, seed=seed * 1000 + i, count_fn=count_fn, approx=approx)[0])
            left -= n; i += 1
        _cache[key] = "\n\n".join(parts)
        while len(_cache) > 256:  # a 2 h sustained run must not keep every prompt it ever built
            _cache.pop(next(iter(_cache)))
    return _cache[key]


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def dist(xs):
    return {"n": sum(x is not None for x in xs), **{f"p{p}": pct(xs, p) for p in (50, 95, 99)}}


# ------------------------------------------------------------------ sampler
def sh(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def sample_once(pid, ssd_dir):
    s = {"t": time.time(), "footprint_gb": None, "swap_used_gb": None, "compressor_gb": None,
         "wired_gb": None, "swapins_gb": None, "swapouts_gb": None, "free_pct": None, "ssd_cache_gb": None, "pageins_gb": None, "swapins_gb": None}
    if pid:
        out = sh(["footprint", "-f", "bytes", "-p", str(pid)])
        for line in out.splitlines():
            if "Footprint:" in line:
                try:
                    s["footprint_gb"] = float(line.split("Footprint:")[1].split()[0]) / 2**30
                except ValueError:
                    pass
                break
    sw = sh(["sysctl", "-n", "vm.swapusage"])  # total = 4096.00M  used = 1234.00M  free = ...
    try:
        s["swap_used_gb"] = float(sw.split("used =")[1].split()[0].rstrip("M")) / 1024
    except (IndexError, ValueError):
        pass
    try:
        pages, size = hs.vm_stat_pages()
        s["compressor_gb"] = pages.get("pages occupied by compressor", 0) * size / 2**30
        s["swapins_gb"] = pages.get("swapins", 0) * size / 2**30   # cumulative since boot
        s["swapouts_gb"] = pages.get("swapouts", 0) * size / 2**30
        s["wired_gb"] = pages.get("pages wired down", 0) * size / 2**30
        s["pageins_gb"] = pages.get("pageins", 0) * size / 2**30  # cumulative counters; the run reports last - first
        s["swapins_gb"] = pages.get("swapins", 0) * size / 2**30
    except Exception:
        pass
    s["free_pct"] = hs.memory_free_percentage()
    s["hot_cache_gb"] = s["hot_cache_max_gb"] = None  # actual use and configured cap of the in-memory prefix cache
    if STATS:
        try:
            rc = httpx.get(STATS["url"] + "/admin/api/stats", headers=STATS["headers"], timeout=3).json().get("runtime_cache") or {}
            for k, f in (("hot_cache_size_bytes", "hot_cache_gb"), ("hot_cache_max_bytes", "hot_cache_max_gb")):
                s[f] = rc[k] / 2**30 if rc.get(k) is not None else None
        except Exception:
            pass
    try:  # kernel pressure level: 1 normal, 2 warn, 4 critical
        s["pressure_level"] = int(sh(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip())
    except ValueError:
        s["pressure_level"] = None
    if ssd_dir and os.path.isdir(ssd_dir):
        out = sh(["du", "-sk", ssd_dir], 30).split()
        s["ssd_cache_gb"] = int(out[0]) / 2**20 if out else None
    return s


GUARD_LOG = {"prefill_throttled": "Prefill throttled", "admission_stalled": "Memory admission stalled",
             "requeued": "after memory pressure", "requeued_many": "Memory pressure: requeued", "hot_cache_shrunk": "hot cache under memory pressure",
             "cache_reclaim": "pressure cache reclaim", "guard_reject": "[guard:", "promotion_skipped": "promotion for"}


class Activity(threading.Thread):
    """Polls the admin activity view: how many requests really run at once, who waits for a slot, guard level."""

    def __init__(self, url, headers, every=0.5):
        super().__init__(daemon=True)
        self.url, self.headers, self.every = url, headers, every
        self.rows, self.waited, self.stop_ev = [], {}, threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            try:
                a = httpx.get(self.url + "/admin/api/activity", headers=self.headers, timeout=3).json()["active_models"]
                m = a.get("models") or []
                for w in (w for x in m for w in x.get("waiting") or []):
                    self.waited[w["request_id"]] = max(self.waited.get(w["request_id"], 0.0), w["elapsed_seconds"])
                mp = a.get("memory_pressure") or {}
                self.rows.append({"waiting": a.get("total_waiting_requests") or 0,
                                  "prefilling": sum(len(x.get("prefilling") or []) for x in m),
                                  "generating": sum(len(x.get("generating") or []) for x in m),
                                  "level": mp.get("pressure_level"), "guard_bytes": mp.get("current_bytes")})
            except Exception:
                pass
            self.stop_ev.wait(self.every)

    def stop(self):
        self.stop_ev.set(); self.join(timeout=10)

    def summary(self, n_requests):
        busy = [r["prefilling"] + r["generating"] for r in self.rows if r["prefilling"] + r["generating"]]
        gen_ = [r["generating"] for r in self.rows if r["generating"]]
        waits = sorted(self.waited.values()) + []
        waits = [0.0] * max(n_requests - len(waits), 0) + waits  # requests never seen waiting waited under one poll
        levels = {}
        for r in self.rows:
            levels[str(r["level"])] = levels.get(str(r["level"]), 0) + 1
        return {"polls": len(self.rows), "active_batch_mean": statistics.fmean(busy) if busy else None,
                "active_batch_max": max(busy, default=None), "generating_batch_mean": statistics.fmean(gen_) if gen_ else None,
                "waiting_max": max((r["waiting"] for r in self.rows), default=None), "requests_that_waited": len(self.waited),
                "queue_wait_s": dist(waits), "guard_level_polls": levels,
                "guard_bytes_peak": max((r["guard_bytes"] for r in self.rows if r["guard_bytes"]), default=None)}


def guard_events(path, offset):
    """Count memory-guard log lines written since `offset`."""
    with open(path, "rb") as f:
        f.seek(offset)
        lines = f.read().decode("utf-8", "replace").splitlines()
    return {k: sum(v in ln for ln in lines) for k, v in GUARD_LOG.items()}


def mlx_memory(path, t0, t1):
    """Peak and mean of the server's MLX active/cache bytes between two epoch times (omlx_mlxmem.py)."""
    if not os.path.exists(path):
        return None
    rows = [json.loads(ln) for ln in open(path) if ln.endswith("\n")]
    rows = [r for r in rows if t0 <= r["t"] <= t1]
    if not rows:
        return None
    return {"samples": len(rows), "active_peak_gb": max(r["active"] for r in rows) / 2**30,
            "active_mean_gb": statistics.fmean(r["active"] for r in rows) / 2**30,
            "cache_peak_gb": max(r["cache"] for r in rows) / 2**30}


class Sampler(threading.Thread):
    def __init__(self, pid, ssd_dir, every):
        super().__init__(daemon=True)
        self.pid, self.ssd, self.every, self.rows, self.stop_ev = pid, ssd_dir, every, [], threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            self.rows.append(sample_once(self.pid, self.ssd))
            self.stop_ev.wait(self.every)

    def stop(self):
        self.stop_ev.set(); self.join(timeout=30)


# ------------------------------------------------------------------ requests
async def one_request(ac, url, headers, model, messages, out_tokens, t0, timeout):
    """Stream one chat completion. Returns (row fields, completion text)."""
    _, body = hc.build_request(messages, out_tokens, model, "openai", True,
                               {"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    sent = time.monotonic()
    first = last = None
    n_delta = 0
    usage: dict = {}
    text, status, err, http = [], "ok", None, None
    try:
        async with ac.stream("POST", url + "/v1/chat/completions", json=body, headers=headers, timeout=timeout) as r:
            http = r.status_code
            if r.status_code != 200:
                await r.aread()
                status, err = "http_error", r.text[:200]
            else:
                async for raw in r.aiter_lines():
                    line = raw.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    hc._merge_usage(usage, hc._dig_usage(chunk))
                    content, reasoning = hc._openai_parts(chunk)
                    if content or reasoning:
                        now = time.monotonic()
                        first = first or now
                        last = now
                        n_delta += 1
                    if content:
                        text.append(content)
    except Exception as e:  # timeouts, resets: recorded, not raised
        status, err = "exception", f"{type(e).__name__}: {str(e)[:120]}"
    end = time.monotonic()
    ntok = hc._first(usage, hc.USAGE_COMPLETION_KEYS)
    if status == "ok" and ntok is None:  # stream ended without usage: the server aborted it
        status, err = "incomplete", "stream ended without usage"
    ptok = hc._first(usage, hc.USAGE_PROMPT_KEYS)
    cached = hc._first(usage, hc.USAGE_CACHED_KEYS)
    if cached is None and isinstance(usage.get("prompt_tokens_details"), dict):
        cached = hc._first(usage["prompt_tokens_details"], hc.USAGE_CACHED_KEYS)
    ttft = first - sent if first else None
    tpot = (last - first) / (ntok - 1) if first and last and ntok and ntok > 1 else None
    st = hc.server_timing_from_usage(usage)
    return {
        "sent_s": sent - t0, "status": status, "http_status": http, "error": err,
        "prompt_tokens": ptok, "cached_tokens": cached, "output_tokens": ntok,
        "ttft_s": ttft, "tpot_s": tpot, "e2e_s": end - sent,
        "server_ttft_s": st["ttft_s"], "server_prefill_s": st["prefill_s"],
        "server_decode_tps": st["decode_tps"],
        # queue time: client TTFT minus the server's own TTFT (which starts at admission); null if either is missing
        "queue_s": max(ttft - st["ttft_s"], 0.0) if ttft is not None and st["ttft_s"] is not None else None,
        "mtp": hc.mtp_fields_from_usage(usage) or None,
        "usage_keys": sorted(usage) if usage else None,
        "n_deltas": n_delta,
    }, "".join(text)


def slo_ok(row, slo):
    if row["status"] != "ok" or row["ttft_s"] is None:
        return False
    ptok = row["prompt_tokens"] or 0
    unc = ptok - (row["cached_tokens"] or 0)
    ttft_lim = slo["ttft_base_s"] + max(unc, 0) / slo["prefill_tok_s"]
    return row["ttft_s"] <= ttft_lim and (row["tpot_s"] is None or row["tpot_s"] <= slo["tpot_s"])


# ------------------------------------------------------------------ scenario expansion
def expand(sc, seed):
    """-> list of job dicts: {cls, kind, tokens, shared_tokens, shared_seed, seed, out, at, turns, add, think}"""
    rng = random.Random(seed)
    jobs = []
    for gi, g in enumerate(sc["groups"]):
        for i in range(g.get("count", 1)):
            jobs.append({"cls": g["name"], "kind": g.get("kind", "prose"), "tokens": g.get("tokens", 0),
                         "shared_tokens": g.get("shared_prefix_tokens", 0), "shared_seed": g.get("shared_seed", seed + 1 + gi),
                         "seed": seed * 100 + len(jobs), "out": g.get("out", 128), "at": g.get("at", 0.0),
                         "turns": g.get("turns", 1), "add": g.get("add_tokens", 0), "think": g.get("think_s", 0.0),
                         "slo": g.get("slo")})
    arr = sc.get("arrival", {"type": "simultaneous"})
    t = arr["type"]
    if t == "poisson":
        rng.shuffle(jobs)
        at = 0.0
        for j in jobs:
            j["at"] += at
            at += rng.expovariate(arr["rate_rps"])
    elif t == "staggered":
        for i, j in enumerate(jobs):
            j["at"] += i * arr["gap_s"]
    elif t == "burst":  # waves of `size` requests, `gap_s` apart
        for i, j in enumerate(jobs):
            j["at"] += (i // arr["size"]) * arr["gap_s"]
    elif t != "simultaneous":
        raise SystemExit(f"unknown arrival {t}")
    return jobs


async def run_job(job, ctx, rows):
    await asyncio.sleep(max(0, job["at"] - (time.monotonic() - ctx["t0"])))
    msgs = []
    for turn in range(job["turns"]):
        body_tokens = job["tokens"] if turn == 0 else job["add"]
        def build():
            head = blocks(job["shared_tokens"], job["shared_seed"], job["kind"], ctx["count"], ctx["approx"]) + "\n\n" if job["shared_tokens"] else ""
            uniq = max(body_tokens - (job["shared_tokens"] if turn == 0 else 0), 0)
            body = blocks(uniq, job["seed"] * 10 + turn, job["kind"], ctx["count"], ctx["approx"]) if uniq else ""
            return (head if turn == 0 else "") + body
        text = await asyncio.to_thread(build)
        msgs.append({"role": "user", "content": text + "\n\n" + INSTR.format(n=max(job["out"] // 2, 10))})
        async with ctx["sem"]:
            f, reply = await one_request(ctx["ac"], ctx["url"], ctx["headers"], ctx["model"], msgs, job["out"], ctx["t0"], ctx["timeout"])
        slo = {**ctx["slo"], **(job["slo"] or {})}
        rows.append({"record_type": "request", "run_id": ctx["run_id"], "scenario": ctx["name"], "cls": job["cls"],
                     "job_seed": job["seed"], "turn": turn, "planned_at_s": job["at"], "target_prompt_tokens": body_tokens,
                     "shared_prefix_tokens": job["shared_tokens"] or None, **f, "slo_met": slo_ok(f, slo)})
        if f["status"] != "ok":
            break
        msgs.append({"role": "assistant", "content": reply})
        if job["think"] and turn + 1 < job["turns"]:
            await asyncio.sleep(job["think"])


async def run_sustained(sc, ctx, rows, jobs_tpl):
    """Closed loop: `workers` loops, each issuing the next class in rotation until duration_s."""
    s = sc["sustained"]
    end = ctx["t0"] + (ctx["duration_override"] or s["duration_s"])
    counter = [0]

    async def worker(w):
        while time.monotonic() < end and not ctx["stop"].is_set():
            tpl = dict(jobs_tpl[(counter[0]) % len(jobs_tpl)])
            counter[0] += 1
            tpl["seed"] = tpl["seed"] + 10007 * counter[0]
            tpl["at"] = 0.0
            await run_job(tpl, ctx, rows)
    await asyncio.gather(*(worker(w) for w in range(s["workers"])))


async def calibrate(ac, url, headers, model, count, approx, timeout):
    """Send one 4K-target prompt with max_tokens=1 and learn server tokens per generator token."""
    SCALE[0] = 1.0
    text = blocks(4096, 99, "prose", count, approx)
    f, _ = await one_request(ac, url, headers, model, [{"role": "user", "content": text}], 1, time.monotonic(), timeout)
    if f["prompt_tokens"] and f["status"] == "ok":
        SCALE[0] = (f["prompt_tokens"] - 10) / 4096  # ~10 tokens of chat template
    return SCALE[0]


# ------------------------------------------------------------------ main
async def amain(a):
    sc = yaml.safe_load(open(a.scenarios))["scenarios"][a.scenario]
    if a.concurrency:  # sweep helper: override workers / group count
        if "sustained" in sc:
            sc["sustained"]["workers"] = a.concurrency
        else:
            sc["groups"][0]["count"] = a.concurrency
    key = pathlib.Path(a.api_key_file).read_text().strip() if a.api_key_file else os.environ.get("OMLX_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    count, approx = gen.token_counter(a.model_dir)
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=256)) as ac:
        model = a.model
        if not model:
            r = await ac.get(a.url + "/v1/models", headers=headers)
            model = r.json()["data"][0]["id"]
        scale = await calibrate(ac, a.url, headers, model, count, approx, a.timeout)
        jobs = expand(sc, a.seed * 1_000_000 + zlib.crc32((a.seed_key or a.run_id).encode()) % 10_000 * 100)
        slo = {"ttft_base_s": 3.0, "prefill_tok_s": 1000.0, "tpot_s": 0.15, **sc.get("slo", {})}
        # prebuild every prompt block before the clock starts: generation must not skew arrivals
        if "sustained" not in sc:
            for j in jobs:
                if j["shared_tokens"]:
                    blocks(j["shared_tokens"], j["shared_seed"], j["kind"], count, approx)
                blocks(max(j["tokens"] - j["shared_tokens"], 0), j["seed"] * 10, j["kind"], count, approx)
        log = mtp_log.MTPLogTail(a.server_log) if a.server_log else None
        STATS.update(url=a.url, headers=headers)
        sampler = Sampler(a.pid, a.ssd_dir, a.sample_every)
        sampler.start()
        activity = Activity(a.url, headers)
        activity.start()
        log_offset = os.path.getsize(a.server_log) if a.server_log else 0
        rows: list = []
        ctx = {"ac": ac, "url": a.url, "headers": headers, "model": model, "timeout": a.timeout, "run_id": a.run_id,
               "name": a.scenario, "slo": slo, "count": count, "approx": approx, "t0": time.monotonic(),
               "sem": asyncio.Semaphore(sc.get("client_inflight", 10_000)),
               "stop": asyncio.Event(), "duration_override": a.duration_s}
        # SIGTERM = stop issuing sustained work, let in-flight requests finish, write the records (abort-on-error watchers use it)
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, ctx["stop"].set)
        wall0 = time.time()
        if "sustained" in sc:
            await run_sustained(sc, ctx, rows, jobs)
        else:
            await asyncio.gather(*(run_job(j, ctx, rows) for j in jobs))
        wall = time.monotonic() - ctx["t0"]
        sampler.stop()
        activity.stop()
    ok = [r for r in rows if r["status"] == "ok"]
    mtp = log.collect(timeout_s=1.0) if log else []
    acc = sum(m.accepted for m in mtp); drf = sum(m.drafted for m in mtp)
    samples = [{"record_type": "sample", "run_id": a.run_id, "t_s": s["t"] - wall0, **{k: v for k, v in s.items() if k != "t"}} for s in sampler.rows]
    delta = lambda k: (lambda v: round(v[-1] - v[0], 3) if len(v) > 1 else None)([s[k] for s in sampler.rows if s[k] is not None])
    peak = lambda k: max((s[k] for s in sampler.rows if s[k] is not None), default=None)
    by_cls = {}
    for c in sorted({r["cls"] for r in rows}):
        rs = [r for r in rows if r["cls"] == c]
        by_cls[c] = {"n": len(rs), "ok": sum(r["status"] == "ok" for r in rs), "slo_met": sum(r["slo_met"] for r in rs),
                     "ttft_s": dist([r["ttft_s"] for r in rs]), "tpot_s": dist([r["tpot_s"] for r in rs]),
                     "e2e_s": dist([r["e2e_s"] for r in rs if r["status"] == "ok"]), "queue_s": dist([r["queue_s"] for r in rs])}
    timeline = []  # 10-minute windows by send time: requests, failures, SLO met
    for w in range(int(max((r["sent_s"] for r in rows), default=0) // 600) + 1):
        rs = [r for r in rows if r["sent_s"] // 600 == w]
        timeline.append({"window_start_s": w * 600, "n": len(rs), "failed": sum(r["status"] != "ok" for r in rs),
                         "slo_met": sum(r["slo_met"] for r in rs), "ttft_p95_s": pct([r["ttft_s"] for r in rs], 95)})
    out_tok = sum(r["output_tokens"] or 0 for r in ok)
    good_tok = sum(r["output_tokens"] or 0 for r in rows if r["slo_met"])
    summary = {
        "record_type": "summary", "run_id": a.run_id, "scenario": a.scenario, "concurrency_arg": a.concurrency,
        "scenario_spec": sc, "token_scale": scale, "slo": slo, "seed": a.seed, "wall_s": wall, "n_requests": len(rows), "n_ok": len(ok),
        "activity": activity.summary(len(rows)),
        "guard_events": guard_events(a.server_log, log_offset) if a.server_log else None,
        "mlx_memory": mlx_memory(os.path.join(os.path.dirname(a.server_log), "mlxmem.jsonl"), wall0, wall0 + wall) if a.server_log else None,
        "n_failed": len(rows) - len(ok), "slo_attainment": (sum(r["slo_met"] for r in rows) / len(rows)) if rows else None,
        "aggregate_output_tok_s": out_tok / wall if wall else None, "goodput_tok_s": good_tok / wall if wall else None,
        "output_tokens": out_tok, "by_class": by_cls, "timeline": timeline, "stopped_early": ctx["stop"].is_set(),
        "mtp_log": {"sequences": len(mtp), "accepted": acc, "drafted": drf, "accept_rate": acc / drf if drf else None,
                    "tokens": sum(m.tokens for m in mtp), "cycles": sum(m.cycles for m in mtp)},
        "peak_footprint_gb": peak("footprint_gb"), "peak_swap_used_gb": peak("swap_used_gb"),
        "peak_compressor_gb": peak("compressor_gb"), "peak_hot_cache_gb": peak("hot_cache_gb"), "hot_cache_max_gb": peak("hot_cache_max_gb"), "min_free_pct": min((s["free_pct"] for s in sampler.rows if s["free_pct"] is not None), default=None),
        "ssd_cache_gb_end": next((s["ssd_cache_gb"] for s in reversed(sampler.rows) if s["ssd_cache_gb"] is not None), None),
        "n_samples": len(samples),
        "pagein_gb": delta("pageins_gb"), "swapin_gb": delta("swapins_gb"),
        "swapout_gb": delta("swapouts_gb"),
        "swapin_mb_s": (delta("swapins_gb") * 1024 / wall) if delta("swapins_gb") is not None and wall else None,
        "swapout_mb_s": (delta("swapouts_gb") * 1024 / wall) if delta("swapouts_gb") is not None and wall else None,
        "max_pressure_level": max((x.get("pressure_level") for x in sampler.rows if x.get("pressure_level") is not None), default=None),
        "footprint_end_gb": next((x["footprint_gb"] for x in reversed(sampler.rows) if x["footprint_gb"] is not None), None),
    }
    with open(a.out, "a") as f:
        for rec in [*rows, *samples, summary]:
            f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: summary[k] for k in ("scenario", "concurrency_arg", "n_requests", "n_failed", "slo_attainment",
                                              "aggregate_output_tok_s", "goodput_tok_s", "peak_footprint_gb", "peak_swap_used_gb", "wall_s")}))
    for c, v in by_cls.items():
        print(f"  {c}: n={v['n']} ok={v['ok']} slo={v['slo_met']} ttft p50/p95={v['ttft_s']['p50']}/{v['ttft_s']['p95']} tpot p50/p95={v['tpot_s']['p50']}/{v['tpot_s']['p95']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=str(pathlib.Path(__file__).with_name("scenarios.yaml")))
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", default=time.strftime("%Y%m%dT%H%M%S"))
    ap.add_argument("--url", default="http://127.0.0.1:18000")
    ap.add_argument("--model")
    ap.add_argument("--model-dir")
    ap.add_argument("--api-key-file")
    ap.add_argument("--pid", type=int)
    ap.add_argument("--ssd-dir")
    ap.add_argument("--server-log")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration-s", type=float, help="override sustained.duration_s")
    ap.add_argument("--seed-key", help="string hashed into prompt seeds (default run id); equal keys+seed give equal prompts across arms")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--sample-every", type=float, default=3.0)
    a = ap.parse_args()
    if ":8000" in a.url:
        raise SystemExit("refusing production port")
    asyncio.run(amain(a))


if __name__ == "__main__":
    main()
