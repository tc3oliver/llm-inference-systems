"""Fused-expert engagement per checkpoint: load one model in a fresh server process, send two short requests (MTP depth 2), and count the server-log lines
that say the fused routed-expert decode and verify-window paths engaged. The server logs these once per process, so each arm needs its own server.

    python engage_check.py MODEL_ID      prints one JSON line: counts of the engagement lines written after the model was loaded
"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mtp_multiprompt as mp  # noqa: E402
from harness import client as client_mod, server as server_mod, settings as settings_mod  # noqa: E402

model = sys.argv[1]; cfg = settings_mod.load(); log = pathlib.Path(cfg.server_log); mark = log.stat().st_size if log.exists() else 0
server_mod.apply_settings(cfg, {**mp.BASE, **mp.SETTINGS["d2"]}, model=model); r = server_mod.reload_model(cfg, model=model)
if r.get("load_status") != 200: sys.exit(f"FATAL: load returned {r.get('load_status')}")
for text in ("Write a short Python function that reverses a list.", "Name three rivers in Europe, one per line."):
    client_mod.run_chat([{"role": "user", "content": text}], 64, model=model, cfg=cfg, stream=False, extra_body={"temperature": 0})
new = log.read_text(errors="replace")[mark:]
keys = {"fused_decode_engaged": "fused routed-expert decode engaged", "fused_verify_window_engaged": "fused verify-window experts engaged",
        "oqh_modules_loaded": "oQh:", "gdn_fused_verify_engaged": "fused verify engaged"}
print(json.dumps({"model": model, **{k: new.count(v) for k, v in keys.items()}}))
