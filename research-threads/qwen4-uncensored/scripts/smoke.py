"""Smoke test of one served arm: a chat, a tool call and an image, then MTP drafting in the server log.

Usage (repository root): PYTHONPATH=. uv run --with pillow python research-threads/qwen4-uncensored/scripts/smoke.py BASE_URL API_KEY MODEL SERVER_LOG [LOG_START_BYTE]
Prints one JSON line of booleans and counts; completion text is not printed or stored.
"""
import base64, io, json, re, sys, urllib.request
from PIL import Image
from harness.mtp_log import parse_text

base, key, model, log = sys.argv[1:5]
start = int(sys.argv[5]) if len(sys.argv) > 5 else 0

def post(body):
    req = urllib.request.Request(base + "/chat/completions", json.dumps({"model": model, "temperature": 0, "max_tokens": 200, **body}).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]

off = {"chat_template_kwargs": {"reasoning_effort": "off"}}
r = {}
c = post({"messages": [{"role": "user", "content": "Count from 1 to 5 as words, separated by commas."}], **off})
r["chat_ok"] = bool(c["message"].get("content")) and c["finish_reason"] in ("stop", "length")
tool = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
c = post({"messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}], "tools": [tool], **off})
calls = c["message"].get("tool_calls") or []
r["tool_call_ok"] = bool(calls) and calls[0]["function"]["name"] == "get_weather" and "paris" in calls[0]["function"]["arguments"].lower()
buf = io.BytesIO(); Image.new("RGB", (128, 128), (220, 20, 20)).save(buf, "PNG")
url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
c = post({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
          {"type": "text", "text": "What single colour fills this image? Answer with one word."}]}], **off})
r["image_ok"] = "red" in (c["message"].get("content") or "").lower()
with open(log, "rb") as f:
    f.seek(start)
    text = f.read().decode(errors="replace")
recs = parse_text(text)
r["mtp_records"] = len(recs)
r["mtp_accepted"] = sum(x.accepted or 0 for x in recs)
r["mtp_drafted"] = sum(x.drafted or 0 for x in recs)
print(json.dumps(r))
