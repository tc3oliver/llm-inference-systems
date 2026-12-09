"""Greedy decode agreement, one server at a time.
  gen PORT CONC N TOKFILE   -> seeded token-id prompts (256 tokens), 128 greedy tokens each; token ids to TOKFILE
                               (kept outside the repository: they are model output)
  cmp TOKFILE_A TOKFILE_B CONC OUT -> per prompt: identical, first divergence, 12-hex hashes (no tokens)"""
import concurrent.futures as cf, hashlib, json, random, sys, urllib.request
mode = sys.argv[1]
if mode == "gen":
    port, conc, n, tok = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    rng = random.Random(0)
    prompts = [[rng.randrange(1000, 60000) for _ in range(256)] for _ in range(n)]
    def run(p):
        req = json.dumps({"model": "qwen4", "prompt": p, "max_tokens": 128, "temperature": 0, "ignore_eos": True,
                          "return_tokens_as_token_ids": True, "logprobs": 0}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/completions", req,
                                                                     {"Content-Type": "application/json"}), timeout=600))
        return [int(t.split(":")[1]) for t in r["choices"][0]["logprobs"]["tokens"]]
    with cf.ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(run, prompts))
    json.dump(res, open(tok, "w"))
    print("GEN", tok, len(res))
else:
    a, b, conc, out = json.load(open(sys.argv[2])), json.load(open(sys.argv[3])), int(sys.argv[4]), sys.argv[5]
    rows = []
    for i, (x, y) in enumerate(zip(a, b)):
        div = next((j for j, (p, q) in enumerate(zip(x, y)) if p != q), None)
        rows.append({"conc": conc, "pair": sys.argv[6] if len(sys.argv) > 6 else "", "i": i, "identical": x == y,
                     "first_divergence": div, "len": len(x),
                     "sha_a": hashlib.sha256(json.dumps(x).encode()).hexdigest()[:12],
                     "sha_b": hashlib.sha256(json.dumps(y).encode()).hexdigest()[:12]})
    with open(out, "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"AGREE {rows[0]['pair']} conc={conc} identical {sum(r['identical'] for r in rows)}/{len(rows)} "
          f"divergence at {sorted(r['first_divergence'] for r in rows if r['first_divergence'] is not None)}")
