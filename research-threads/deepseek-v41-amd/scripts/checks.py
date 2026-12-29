"""Correctness gate and natural-text speed for one server. One JSON line per check; exit 1 on a failure."""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8000"
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}


def post(path, **body):
    body = {"model": "dsv41", "temperature": 0, **body}
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), HDR)
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    out["_s"] = time.perf_counter() - t
    return out


def chat(text, n, **kw):
    return post("/v1/chat/completions", messages=[{"role": "user", "content": text}], max_tokens=n, **kw)


def answer(r):
    return r["choices"][0]["message"].get("content") or ""


def degenerate(text):
    """True when the tail is mostly one repeated fragment."""
    tail = text[-1500:]
    grams = [tail[i:i + 20] for i in range(max(0, len(tail) - 20))]
    return bool(grams) and len(set(grams)) / len(grams) < 0.3


def math():
    r = chat("Calculate 17 * 23. Answer with the number only.", 2048)
    return "391" in answer(r), answer(r)[-80:]


def long_decode():
    r = post("/v1/completions", prompt="A detailed history of the printing press:\n\n", max_tokens=4096, ignore_eos=True)
    return r["usage"]["completion_tokens"] == 4096, {"tokens": r["usage"]["completion_tokens"]}


def long_natural():
    r = chat("Write a detailed 2500-word essay on how operating systems schedule threads.", 6000)
    t = answer(r)
    return len(t) > 4000 and not degenerate(t), {"chars": len(t), "finish": r["choices"][0]["finish_reason"]}


def tool():
    fn = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    r = chat("What is the weather in Taipei right now? Use the tool.", 2048, tools=[fn])
    calls = r["choices"][0]["message"].get("tool_calls") or []
    ok = len(calls) == 1 and "taipei" in json.loads(calls[0]["function"]["arguments"]).get("city", "").lower()
    return ok, [c["function"] for c in calls]


def needle():
    lines = [f"Record {i}: shelf {i * 7 % 101} holds {i * 13 % 997} boxes." for i in range(2500)]
    lines.insert(800, "The access code for the archive is 60417.")
    r = chat("\n".join(lines) + "\n\nWhat is the access code for the archive?", 2048)
    return "60417" in answer(r), {"prompt_tokens": r["usage"]["prompt_tokens"], "answer": answer(r)[-80:]}


def speed(conc):
    topics = ["TCP congestion control", "B-trees", "garbage collection", "virtual memory", "consensus protocols",
              "compiler optimization", "file systems", "public-key cryptography"]
    t = time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        rs = list(ex.map(lambda x: chat(f"Explain {x} in depth with examples.", 512, ignore_eos=True), topics[:conc]))
    n = sum(r["usage"]["completion_tokens"] for r in rs)
    return round(n / (time.perf_counter() - t), 1)


def emit(name, ok, detail):
    print(json.dumps({"check": name, "ok": ok, "detail": detail}, ensure_ascii=False), flush=True)
    return ok


def safe(f):
    try:
        return f.__name__, *f()
    except Exception as e:
        return f.__name__, False, repr(e)


chat("Hello", 32)
with ThreadPoolExecutor(5) as ex:   # correctness checks are independent and not timed
    good = all([emit(*x) for x in ex.map(safe, [math, long_decode, long_natural, tool, needle])])
if not good:
    sys.exit(1)
for c in (1, 8):                    # timed, so one at a time; median of 3
    runs = [speed(c) for _ in range(3)]
    emit(f"natural_tok_s_c{c}", True, {"median": sorted(runs)[1], "runs": runs})
