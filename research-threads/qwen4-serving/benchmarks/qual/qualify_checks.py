"""Qualification checklist for one oMLX server (:18000 research port, or production by explicit flag).

  python qualify_checks.py --url URL --model ID [--api-key-file F] [--server-log LOG] [--model-dir DIR] [--allow-production]

Checks (each prints one JSON line {check, ok, detail}; exit 1 if any failed):
  models          the model is listed
  openai_chat     non-streaming chat, finish reason and usage present
  openai_stream   streaming chat with usage on the last chunk
  anthropic_chat  /v1/messages non-streaming
  anthropic_stream /v1/messages streaming ends with message_stop
  tool_openai     tool call comes back as tool_calls with parsable JSON arguments
  tool_anthropic  tool_use block with an input object
  mtp_active      a 96-token completion adds an MTP[...] line with drafted > 0 to the server log
  prefix_cache    the same ~3K-token prompt twice: second cached_tokens >= 80% of prompt_tokens
  determinism     two identical temperature-0 requests give identical text
  image_input     a generated 64x64 PNG as image_url is accepted (200 + non-empty text), else the exact status is reported
Prompts are generated here; no third-party text. Responses are not stored beyond the one-line detail.
"""
import argparse, base64, json, pathlib, struct, sys, time, zlib
import httpx

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:18000")
p.add_argument("--model")
p.add_argument("--api-key-file")
p.add_argument("--server-log")
p.add_argument("--allow-production", action="store_true")
a = p.parse_args()
if ":8000" in a.url and not a.allow_production:
    sys.exit("refusing :8000 without --allow-production (lead only)")
key = pathlib.Path(a.api_key_file).read_text().strip() if a.api_key_file else None
H = {"Authorization": f"Bearer {key}"} if key else {}
c = httpx.Client(base_url=a.url, headers=H, timeout=300)
results = []


def check(name):
    def deco(fn):
        t = time.time()
        try:
            detail = fn()
            ok = True
        except Exception as e:  # a failed assertion or HTTP error is the result, not a crash
            ok, detail = False, f"{type(e).__name__}: {str(e)[:200]}"
        results.append(ok)
        print(json.dumps({"check": name, "ok": ok, "detail": detail, "s": round(time.time() - t, 1)}), flush=True)
        return fn
    return deco


def post(path, body, **kw):
    r = c.post(path, json=body, **kw)
    assert r.status_code == 200, f"HTTP {r.status_code}: {r.text[:160]}"
    return r


MODEL = a.model or c.get("/v1/models").json()["data"][0]["id"]
MSG = [{"role": "user", "content": "Reply with one short sentence about the number seven."}]
TOOL_O = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
TOOL_A = [{"name": "get_weather", "description": "Weather for a city",
           "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
ASK = [{"role": "user", "content": "What is the weather in Taipei? Use the tool."}]


@check("models")
def _():
    ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
    assert MODEL in ids, ids
    return ids


@check("openai_chat")
def _():
    j = post("/v1/chat/completions", {"model": MODEL, "messages": MSG, "max_tokens": 48, "temperature": 0,
                                      "chat_template_kwargs": {"enable_thinking": False}}).json()
    assert j["choices"][0]["finish_reason"] and j["usage"]["completion_tokens"] > 0 and j["choices"][0]["message"]["content"]
    return {"finish": j["choices"][0]["finish_reason"], "usage": j["usage"]["completion_tokens"]}


@check("openai_stream")
def _():
    n = 0; usage = None
    with c.stream("POST", "/v1/chat/completions", json={"model": MODEL, "messages": MSG, "max_tokens": 48, "stream": True,
                  "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}) as r:
        assert r.status_code == 200, r.status_code
        for line in r.iter_lines():
            if line.startswith("data:") and "[DONE]" not in line:
                j = json.loads(line[5:]); n += 1; usage = j.get("usage") or usage
    assert n > 2 and usage and usage.get("completion_tokens", 0) > 0, (n, usage)
    return {"chunks": n}


@check("anthropic_chat")
def _():
    j = post("/v1/messages", {"model": MODEL, "max_tokens": 48, "messages": MSG, "temperature": 0}).json()
    assert j["type"] == "message" and any(b.get("text") or b.get("thinking") for b in j["content"]), j
    return {"stop": j.get("stop_reason")}


@check("anthropic_stream")
def _():
    ev = []
    with c.stream("POST", "/v1/messages", json={"model": MODEL, "max_tokens": 48, "messages": MSG, "stream": True}) as r:
        assert r.status_code == 200, r.status_code
        for line in r.iter_lines():
            if line.startswith("event:"):
                ev.append(line[6:].strip())
    # a leading ping is legal; the stream must still open the message, carry deltas and close it
    assert "message_start" in ev and "content_block_delta" in ev and ev[-1] == "message_stop", ev[:4] + ev[-2:]
    return {"events": len(ev), "first": ev[0]}


@check("tool_openai")
def _():
    j = post("/v1/chat/completions", {"model": MODEL, "messages": ASK, "tools": TOOL_O, "max_tokens": 200, "temperature": 0,
                                      "chat_template_kwargs": {"enable_thinking": False}}).json()
    tc = j["choices"][0]["message"].get("tool_calls")
    assert tc, j["choices"][0]
    args = json.loads(tc[0]["function"]["arguments"])
    assert tc[0]["function"]["name"] == "get_weather" and "city" in args, tc
    return {"args": args}


@check("tool_anthropic")
def _():
    j = post("/v1/messages", {"model": MODEL, "max_tokens": 200, "messages": ASK, "tools": TOOL_A, "temperature": 0}).json()
    tu = [b for b in j["content"] if b.get("type") == "tool_use"]
    assert tu and isinstance(tu[0]["input"], dict) and "city" in tu[0]["input"], j["content"]
    return {"input": tu[0]["input"]}


@check("mtp_active")
def _():
    if not a.server_log:
        raise AssertionError("no --server-log given")
    log = pathlib.Path(a.server_log)
    before = log.stat().st_size
    post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "Count from one to thirty in words."}],
                                  "max_tokens": 96, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    time.sleep(1.5)
    with log.open(errors="replace") as f:
        f.seek(before); new = f.read()
    import re
    m = re.findall(r"MTP\[[^\]]*\].*?accept=(\d+)/(\d+)", new)
    assert m and int(m[-1][1]) > 0, "no MTP summary line with drafted tokens"
    return {"accept": f"{m[-1][0]}/{m[-1][1]}"}


@check("prefix_cache")
def _():
    body = " ".join(f"Item {i} is a short unrelated sentence about topic {i * 7 % 13}." for i in range(330))
    msgs = [{"role": "user", "content": f"Session {time.time_ns()}\n{body}\n\nSay OK."}]
    req = {"model": MODEL, "messages": msgs, "max_tokens": 4, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    u1 = post("/v1/chat/completions", req).json()["usage"]
    u2 = post("/v1/chat/completions", req).json()["usage"]
    cached = u2.get("cached_tokens") or (u2.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    assert u2["prompt_tokens"] > 2000 and cached >= 0.8 * u2["prompt_tokens"], (u1, u2)
    return {"prompt": u2["prompt_tokens"], "cached": cached}


@check("determinism")
def _():
    req = {"model": MODEL, "messages": [{"role": "user", "content": "List five prime numbers and one fact about each."}],
           "max_tokens": 96, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    t = [post("/v1/chat/completions", req).json()["choices"][0]["message"]["content"] for _ in range(2)]
    assert t[0] == t[1], "outputs differ"
    return {"chars": len(t[0])}


def png(w=64, h=64):
    raw = b"".join(b"\x00" + b"".join(bytes([(x * 4) % 256, (y * 4) % 256, 128]) for x in range(w)) for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


@check("image_input")
def _():
    uri = "data:image/png;base64," + base64.b64encode(png()).decode()
    j = post("/v1/chat/completions", {"model": MODEL, "max_tokens": 40, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
             "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                                      {"type": "text", "text": "Describe this image in a few words."}]}]}).json()
    assert j["choices"][0]["message"]["content"], j
    return {"prompt_tokens": j["usage"]["prompt_tokens"]}


print(json.dumps({"summary": True, "passed": sum(results), "total": len(results), "model": MODEL}))
sys.exit(0 if all(results) else 1)
