"""KV-quantization quality probe against a running oMLX server (loopback).

Two checks per server, written as one JSON line each to --out (no completion text is stored, only hashes):
  niah  -- a seeded needle inside ~N tokens of seeded filler; exact-match of the code in the answer.
  trace -- greedy 160-token continuation with top-10 logprobs; per position a hash of the chosen token and
           top-10 (hash, logprob). Grade with qsa_quality_grade.py: positions before the first divergence
           from the reference arm share a context, so top-k KL and top-1 agreement are valid there.
usage: qsa_quality.py --url URL --key-file F --label L --out O [--tokens 30000] [--niah 8] [--traces 6]
"""
import argparse, hashlib, json, random, urllib.request

WORDS = "river stone cloud engine garden window copper signal harbor lantern valley market bridge forest ledger".split()


def filler(rng, n_tokens):
    out, n = [], 0
    while n < n_tokens:
        s = " ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 16))).capitalize() + ". "
        out.append(s); n += int(len(s) / 3.6) + 1
    return out


def chat(url, key, model, content, max_tokens, logprobs=False):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if logprobs: body.update(logprobs=True, top_logprobs=10)
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    return json.load(urllib.request.urlopen(req, timeout=1800))


def h(s): return hashlib.sha1(s.encode()).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--key-file", required=True)
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=30000)
    ap.add_argument("--niah", type=int, default=8); ap.add_argument("--traces", type=int, default=6)
    a = ap.parse_args()
    key = open(a.key_file).read().strip()
    model = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/models", headers={"Authorization": "Bearer " + key})))["data"][0]["id"]
    out = open(a.out, "a")
    for i in range(a.niah):
        rng = random.Random(1000 + i); parts = filler(rng, a.tokens)
        code = str(rng.randint(100000, 999999)); depth = (i + 0.5) / a.niah
        parts.insert(int(len(parts) * depth), f"IMPORTANT: the vault access code is {code}. ")
        r = chat(a.url, key, model, "".join(parts) + "\n\nWhat is the vault access code? Answer with the number only.", 24)
        ans = r["choices"][0]["message"]["content"] or ""
        out.write(json.dumps({"label": a.label, "kind": "niah", "i": i, "depth": round(depth, 3), "ok": code in ans,
                              "prompt_tokens": r["usage"]["prompt_tokens"]}) + "\n"); out.flush()
    for i in range(a.traces):
        rng = random.Random(2000 + i); text = "".join(filler(rng, a.tokens // 2))
        r = chat(a.url, key, model, text + "\n\nWrite a detailed essay about the sentences above.", 160, logprobs=True)
        pos = [{"tok": h(t["token"]), "top": [[h(x["token"]), x["logprob"]] for x in t["top_logprobs"]], "lp": t["logprob"]}
               for t in r["choices"][0]["logprobs"]["content"]]
        out.write(json.dumps({"label": a.label, "kind": "trace", "i": i, "prompt_tokens": r["usage"]["prompt_tokens"], "pos": pos}) + "\n"); out.flush()


main()
