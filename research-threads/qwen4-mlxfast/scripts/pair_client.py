"""Greedy edit-style requests built from this repository's own Python files.

One JSON line per request: task, output hash, token counts, wall seconds.
"""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

FILES = [
    "harness/schema.py",
    "harness/mtp_log.py",
    "harness/server.py",
    "harness/client.py",
    "harness/settings.py",
    "workloads/generator.py",
]
TASKS = {
    "rewrite": "Rewrite the complete file, renaming the most used local variable to a clearer name. Output only the file.",
    "edit": "Add input validation to two functions. Reply only with search/replace blocks quoting the original lines.",
    "extend": "Write one new function in the same style as the existing ones, then a test for it.",
    "explain": "Explain the three most error-prone parts, quoting the relevant lines.",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--api-key-file", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=600)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[3]
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + a.api_key_file.read_text().strip(),
    }
    with open(a.out, "w") as out:
        for name in FILES:
            source = (root / name).read_text()[:12000]
            for task, ask in TASKS.items():
                body = {
                    "model": a.model,
                    "temperature": 0,
                    "max_tokens": a.max_tokens,
                    "messages": [{"role": "user", "content": f"```python\n{source}\n```\n\n{ask}"}],
                }
                request = urllib.request.Request(
                    f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(), headers
                )
                start = time.monotonic()
                with urllib.request.urlopen(request, timeout=600) as response:
                    reply = json.load(response)
                message = reply["choices"][0]["message"]
                text = (message.get("reasoning_content") or "") + "\0" + (message.get("content") or "")
                usage = reply["usage"]
                record = {
                    "file": name,
                    "task": task,
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "wall_s": round(time.monotonic() - start, 3),
                }
                out.write(json.dumps(record) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
