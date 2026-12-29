"""Inside the server container: greedy tokens with logprobs for fixed prompts (4 at a time, so decode steps stay small),
then GSM8K accuracy on the first N questions (16 at a time)."""
import json, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
def post(path, **b):
    r = urllib.request.Request("http://127.0.0.1:8000" + path, json.dumps({"model": "dsv41", "temperature": 0, **b}).encode(), H)
    return json.load(urllib.request.urlopen(r, timeout=900))
sys.argv = ["x"]; src = open("/sweep.py").read().split("def one")[0]; exec(src)
def lp(p):
    c = post("/v1/chat/completions", messages=[{"role": "user", "content": p}], max_tokens=200, logprobs=True, top_logprobs=1, ignore_eos=True)["choices"][0]
    return [(x["token"], x["logprob"]) for x in c["logprobs"]["content"]]
Q = [json.loads(l) for l in open("/gsm8k.jsonl")][: int(os.environ.get("N", "400"))]
num = lambda s: (re.findall(r"-?\d[\d,]*\.?\d*", s) or [""])[-1].replace(",", "").rstrip(".")
def solve(q):
    m = post("/v1/chat/completions", messages=[{"role": "user", "content": q["question"] + "\nEnd with a line 'Answer: <number>'."}], max_tokens=3000)["choices"][0]
    t = (m["message"].get("content") or ""); a = num(t); w = num(q["answer"].split("####")[1])
    try: ok = float(a) == float(w)
    except ValueError: ok = False
    return ok, m["finish_reason"]
with ThreadPoolExecutor(4) as ex: L = list(ex.map(lp, PROMPTS))
json.dump(L, open("/prof/logprobs.json", "w")); print("logprobs", len(L), flush=True)
with ThreadPoolExecutor(16) as ex: R = list(ex.map(solve, Q))
json.dump([r[0] for r in R], open("/prof/gsm8k.json", "w"))
print(json.dumps({"gsm8k": sum(r[0] for r in R) / len(R), "n": len(R), "length_stops": sum(r[1] == "length" for r in R)}), flush=True)
