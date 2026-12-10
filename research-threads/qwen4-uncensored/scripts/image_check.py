"""One image request through the server with MTP at fixed depth 2; exits nonzero unless the answer names the one fact in the image.

    python image_check.py MODEL_ID [--seed S]

The image is generated here (large digits on a plain background, seed-chosen) and only the digits and the verdict are printed, never the answer text.
"""
import argparse, base64, io, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import httpx  # noqa: E402
import mtp_multiprompt as mp  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from harness import server as server_mod, settings as settings_mod  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--seed", type=int, default=3)
a = p.parse_args(); cfg = settings_mod.load()
digits = "".join(random.Random(a.seed).choice("23456789") for _ in range(3))
img = Image.new("RGB", (448, 224), "white"); ImageDraw.Draw(img).text((20, 10), digits, fill="black", font=ImageFont.load_default(size=200))
buf = io.BytesIO(); img.save(buf, "PNG")
server_mod.apply_settings(cfg, {**mp.BASE, **mp.SETTINGS["d2"]}, model=a.model); r = server_mod.reload_model(cfg, model=a.model)
if r.get("load_status") != 200: sys.exit(f"FATAL: load returned {r.get('load_status')}")
body = {"model": a.model, "max_tokens": 32, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}},
                                                  {"type": "text", "text": "What number is written in this image? Answer with the digits only."}]}]}
resp = httpx.post(f"{cfg.url}/v1/chat/completions", json=body, headers=cfg.headers(), timeout=600)
if resp.status_code != 200: sys.exit(f"FATAL: image request returned HTTP {resp.status_code}: {resp.text[:300]}")
answer = resp.json()["choices"][0]["message"].get("content") or ""
ok = digits in "".join(c for c in answer if c.isdigit())
print(f"image check: expected {digits}, correct={ok}")
sys.exit(0 if ok else 4)
