"""Release preparation of a finished oQ4e/oQ4h build directory (run on the final build only).

Usage: prepare_release.py MODEL_DIR --license-from SOURCE_DIR --check-python PYTHON_WITHOUT_XGRAMMAR

1. Refuses unless tokenization_qwen4.py is byte-identical to the Qwen4 release file (sha256 below; same file in Qwen/Qwen4-35B-A3B c93e56b88723 and
   OpenUncensored/Qwen4-35B-A3B-Uncensored 0b86787a3396).
2. Replaces it (never writing through a link) with a copy whose xgrammar import in init_xgrammar is wrapped in try/except ImportError, so that
   transformers' import check no longer demands the optional xgrammar package, and which carries an Apache-2.0 change notice. Line endings are kept.
3. Copies LICENSE from SOURCE_DIR (Apache-2.0; sha256 below).
4. Reduces the imatrix report's cache_path to its file name and refuses if any non-weight text file still holds /Users/ or /Volumes/.
5. Appends one line to BUILD.txt and regenerates SHA256SUMS (every file but itself).
6. Loads the tokenizer with CHECK_PYTHON, which must not be able to import xgrammar, and compares token ids and rendered chat templates with the
   hash recorded for the unmodified file under xgrammar.
"""
import argparse, hashlib, json, re, subprocess, sys
from pathlib import Path

ORIGINAL_SHA = "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18"
EXPECTED_HASH = "ce3dfa40fa24b0ee"
OLD = b"        from xgrammar import TokenizerInfo"
NOTICE = (b"# Modified from Qwen/Qwen4-35B-A3B (Apache License 2.0): the xgrammar import in init_xgrammar is wrapped in try/except ImportError, so\r\n"
          b"# loading the tokenizer no longer requires the optional xgrammar package. No other change.\r\n")

CHECK = r'''
import sys, json, hashlib
try:
    import xgrammar
    sys.exit("xgrammar is importable here; use a Python without it")
except ImportError:
    pass
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
texts = ["Hello, world! 你好,世界。繁體中文測試:臺灣的天氣很好。", "def f(x):\n    return x*2  # 日本語 한국어 français", "<|im_start|>user\nhi<|im_end|>", "   \n\n\t 123456 ", ""]
ids = [tok.encode(t) for t in texts]
msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "你好"}, {"role": "assistant", "content": "ok", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {"a": 1}}}]}, {"role": "tool", "content": "r"}, {"role": "user", "content": "next"}]
tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}]
out = {}
for kw in ({}, {"enable_thinking": False}, {"reasoning_effort": "off"}):
    out[json.dumps(kw)] = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, **kw)
print(hashlib.sha256(json.dumps([ids, out], sort_keys=True).encode()).hexdigest()[:16])
try:
    tok.init_xgrammar()
    sys.exit("init_xgrammar unexpectedly worked without xgrammar")
except ImportError:
    pass
'''


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--license-from", type=Path, required=True)
    ap.add_argument("--check-python", required=True)
    a = ap.parse_args()
    d = a.model_dir
    tok = d / "tokenization_qwen4.py"
    if sha(tok) != ORIGINAL_SHA:
        sys.exit(f"refusing: {tok.name} is not the original Qwen4 file (sha256 {sha(tok)[:16]}...)")
    body = tok.read_bytes()
    if body.count(OLD + b"\r\n") != 1:
        sys.exit("refusing: the xgrammar import line is not where it was recorded")
    new = (b"        try:\r\n            from xgrammar import TokenizerInfo\r\n        except ImportError as exc:\r\n"
           b"            raise ImportError(\"Qwen4Tokenizer.init_xgrammar needs the optional xgrammar package (pip install xgrammar)\") from exc\r\n")
    patched = NOTICE + body.replace(OLD + b"\r\n", new)
    tok.unlink()  # never write through a link into a build directory
    tok.write_bytes(patched)
    lic = a.license_from / "LICENSE"
    if "Apache License" not in lic.read_text()[:200]:
        sys.exit("refusing: LICENSE in --license-from is not the Apache license")
    (d / "LICENSE").unlink(missing_ok=True)
    (d / "LICENSE").write_bytes(lic.read_bytes())
    rep = d / "oq_imatrix_report.json"
    if rep.exists():
        rep.write_text(re.sub(r'"cache_path": "[^"]*"', lambda m: '"cache_path": "%s"' % Path(m.group(0).split('"')[3]).name, rep.read_text()))
    for f in d.rglob("*"):
        if f.is_file() and f.suffix not in (".safetensors", ".model", ".npz"):
            try:
                t = f.read_text()
            except UnicodeDecodeError:
                continue
            if "/Users/" in t or "/Volumes/" in t:
                sys.exit(f"refusing: absolute machine path in {f.relative_to(d)}")
    with open(d / "BUILD.txt", "a") as f:
        f.write("release prep    tokenization_qwen4.py: xgrammar import made optional (Apache-2.0 change notice in the file; original sha256 %s); LICENSE added\n" % ORIGINAL_SHA[:16])
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (d / "SHA256SUMS").write_text("".join(f"{sha(p)}  ./{p.relative_to(d)}\n" for p in files))
    r = subprocess.run([a.check_python, "-c", CHECK, str(d)], capture_output=True, text=True)
    got = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    if r.returncode or got != EXPECTED_HASH:
        sys.exit(f"tokenizer check failed (rc {r.returncode}, hash {got!r}): {r.stderr[-300:]}")
    print("ok: tokenizer loads without xgrammar, ids and chat templates match", EXPECTED_HASH, "|", len(files), "files in SHA256SUMS")


main()
