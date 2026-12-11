"""Endpoint client, dataset fetch, think-stripping and Wilson interval."""

from __future__ import annotations

import json
import time
import math
import os
import random
import re
from pathlib import Path
from typing import Any

import httpx

DEFAULT_CACHE = Path(os.environ.get("EVALS_CACHE", "~/.cache/llm-evals")).expanduser()
ROWS_URL = "https://datasets-server.huggingface.co/rows"


def strip_think(text: str) -> str:
    """Remove reasoning blocks. Handles a truncated block and a template that
    puts the opening tag in the prompt (only a closing tag is then returned)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return re.sub(r"<think>.*", "", text, flags=re.DOTALL).strip()


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def fetch_rows(dataset: str, config: str, split: str, cache: Path = DEFAULT_CACHE,
               client: httpx.Client | None = None) -> list[dict]:
    """All rows of a Hugging Face dataset via the datasets-server HTTP API, cached."""
    path = cache / f"{dataset.replace('/', '__')}.{config}.{split}.json"
    if path.exists():
        return json.loads(path.read_text())
    http = client or httpx.Client(timeout=60, follow_redirects=True)
    rows, offset = [], 0
    while True:
        for wait in (0.3, 5, 15, 30, 60, 120):  # the rows service answers 429 to a burst of pages
            time.sleep(wait)
            r = http.get(ROWS_URL, params={"dataset": dataset, "config": config,
                                           "split": split, "offset": offset, "length": 100})
            if r.status_code not in (429, 500, 502, 503):
                break
        r.raise_for_status()
        body = r.json()
        page = [x["row"] for x in body["rows"]]
        rows += page
        offset += len(page)
        if not page or offset >= body["num_rows_total"]:
            break
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


SHARD: tuple[int, int] | None = None  # (index, count): this process runs items index, index+count, ... of each task


def in_shard(i: int) -> bool:
    """True when item i of a task belongs to this process's shard (always, without --shard)."""
    return SHARD is None or i % SHARD[1] == SHARD[0]


def sample(rows: list, n: int, seed: int) -> list:
    out = random.Random(seed).sample(rows, min(n, len(rows)))
    return [r for i, r in enumerate(out) if in_shard(i)]


class Client:
    """OpenAI-compatible chat and completions client. Returns text and usage only
    to the caller; the caller must not persist the text."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 2048, seed: int = 0,
                 no_thinking: bool = False, timeout: float = 600,
                 transport: httpx.BaseTransport | None = None):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.seed, self.no_thinking = seed, no_thinking
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers,
                                 timeout=timeout, transport=transport)

    def settings(self) -> dict:
        return {"temperature": self.temperature, "max_tokens": self.max_tokens,
                "seed": self.seed, "enable_thinking": not self.no_thinking}

    def _post(self, path: str, body: dict) -> dict:
        r = self.http.post(path, json=body)
        r.raise_for_status()
        return r.json()

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int | None = None) -> tuple[dict, dict]:
        """Returns (message, usage). Reasoning is stripped from message['content']."""
        body: dict[str, Any] = {"model": self.model, "messages": messages,
                                "temperature": self.temperature, "seed": self.seed,
                                "max_tokens": max_tokens or self.max_tokens}
        if tools:
            body["tools"] = tools
        if self.no_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        data = self._post("/chat/completions", body)
        msg = dict(data["choices"][0]["message"])
        msg["content"] = strip_think(msg.get("content") or "")
        return msg, data.get("usage") or {}

    def complete(self, prompt: str, **extra) -> dict:
        body = {"model": self.model, "prompt": prompt, **extra}
        return self._post("/completions", body)

    def runtime_info(self) -> dict:
        """Best effort: model list entry, if the server exposes one."""
        try:
            r = self.http.get("/models")
            for m in r.json().get("data", []):
                if m.get("id") == self.model:
                    return {k: v for k, v in m.items() if isinstance(v, (int, float, bool))}  # no strings: they may carry paths
        except Exception:  # noqa: BLE001, S110 - best effort
            pass
        return {}
