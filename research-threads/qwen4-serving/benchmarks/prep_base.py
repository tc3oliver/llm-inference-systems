"""Create a research base dir for an oMLX server under test (never :8000).

Copies the production settings programmatically, wipes every credential
recursively (keys named *key*, *token*, *secret*, *password*), installs a fresh
test API key (mode 600, never printed), points the model dir at a directory
holding only the model symlink, and applies --set overrides. Prints nothing
secret: only the base path and the redacted override list.

  prep_base.py BASE --release-dir DIR --model-path PATH [--port 18000]
               [--set section.key=value ...] [--model-set key=value ...]
"""
import argparse, json, os, pathlib, secrets, shutil


def wipe(o):
    """Blank every string under a credential-like name; empty credential lists."""
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            cred = any(w in k.lower() for w in ("key", "secret", "password")) or k.lower().endswith("token")
            if cred and isinstance(v, str):
                out[k] = ""
            elif cred and isinstance(v, list):
                out[k] = []
            else:
                out[k] = wipe(v)
        return out
    if isinstance(o, list):
        return [wipe(x) for x in o]
    return o


def coerce(v, key=""):
    if key.endswith("_size") or key.endswith("_bytes_str"):  # "0"/"4GB" are size strings, not ints (server rejects int 0)
        return str(v)
    try:
        return json.loads(v)
    except ValueError:
        return v


def put(d, dotted, value):
    *path, last = dotted.split(".")
    for p in path:
        d = d.setdefault(p, {})
    d[last] = value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--release-dir", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--model-set", action="append", default=[])
    a = ap.parse_args()
    if a.port == 8000:
        raise SystemExit("refusing port 8000")
    base = pathlib.Path(a.base)
    state = pathlib.Path(a.release_dir) / "state"
    base.mkdir(parents=True, exist_ok=True)
    (base / "logs").mkdir(exist_ok=True)
    models = base / "models"
    models.mkdir(exist_ok=True)
    mp = pathlib.Path(a.model_path)
    link = models / mp.name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(mp)

    s = wipe(json.load(open(state / "settings.json")))
    key = secrets.token_urlsafe(24)
    kf = base / "api-key"
    fd = os.open(kf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.write(fd, key.encode()); os.close(fd)
    s["auth"] = {"api_key": key, "skip_api_key_verification": False}
    s["server"].update(host="127.0.0.1", port=a.port, server_aliases=["localhost", "127.0.0.1"])
    s["model"].update(model_dirs=[str(models)], model_dir=str(models))
    s["cache"]["ssd_cache_dir"] = str(base / "ssd-cache")
    s["huggingface"]["hf_cache_enabled"] = False
    for kv in a.set:
        k, v = kv.split("=", 1)
        put(s, k, coerce(v, k))
    sf = base / "settings.json"
    fd = os.open(sf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.write(fd, json.dumps(s, indent=1).encode()); os.close(fd)

    ms = json.load(open(state / "model_settings.json"))
    keep = ms["models"].get(mp.name) or next(v for v in ms["models"].values() if v.get("is_default"))  # a new checkpoint takes the served model's settings
    for kv in a.model_set:
        k, v = kv.split("=", 1)
        keep[k] = coerce(v, k)
    ms["models"] = {mp.name: keep}
    json.dump(ms, open(base / "model_settings.json", "w"), indent=1)
    print(json.dumps({"base": str(base), "model_id": mp.name, "set": a.set, "model_set": a.model_set,
                      "scheduler": s.get("scheduler"), "memory_ceiling_gb": s["memory"].get("memory_guard_custom_ceiling_gb")}))


if __name__ == "__main__":
    main()
