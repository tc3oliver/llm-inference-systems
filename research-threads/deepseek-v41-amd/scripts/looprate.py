"""How often a greedy long answer falls into a repeating loop: 240 different essay prompts, 24 at a time, 6000-token limit.
One JSON line per prompt without text, then a summary. Text goes to /tmp/looprate.jsonl for local reading only."""
import json, os, threading, types
from concurrent.futures import ThreadPoolExecutor
c = types.ModuleType("checks")   # definitions only: the script body runs the whole gate
exec(open("/checks.py").read().split('chat("Hello", 32)')[0], c.__dict__)
S = "operating systems schedule threads|databases recover after a crash|compilers allocate registers|TCP controls congestion|garbage collectors work|file systems keep data consistent|CPUs predict branches|caches stay coherent|hypervisors virtualize memory|distributed systems reach consensus|public-key cryptography works|search engines rank pages|GPUs execute kernels|routers choose paths|flash storage wears out|query optimizers pick plans|linkers resolve symbols|clocks are synchronized|message queues deliver data|load balancers spread traffic".split("|")
F = ["Write a detailed 2500-word essay on how {}.", "Write a detailed 2000-word tutorial on how {}.", "Explain in about 2500 words how {}, with examples.", "Write a long technical report on how {}.",
     "Write a 2500-word history of how {}.", "Write a detailed 2500-word essay for students on how {}.", "Compare the main approaches to how {} in about 2500 words.", "Write a 2500-word critical review of how {}.",
     "Write a detailed 3000-word essay on how {}.", "Describe in about 2000 words how {}, step by step.", "Write a 2500-word interview-style article on how {}.", "Write a detailed 2500-word lecture on how {}."]
P = [f.format(s) for f in F for s in S]; lock = threading.Lock(); out = open("/tmp/looprate.jsonl", "w"); R = []
def one(i):
    r = c.chat(P[i], 6000); m = r["choices"][0]["message"]; a, z = m.get("content") or "", m.get("reasoning") or m.get("reasoning_content") or ""
    x = {"i": i, "finish": r["choices"][0]["finish_reason"], "tokens": r["usage"]["completion_tokens"], "answer_chars": len(a), "reasoning_chars": len(z), "loop": c.degenerate(a) or c.degenerate(z)}
    with lock: R.append(x); out.write(json.dumps({"i": i, "reasoning": z, "answer": a}) + "\n"); out.flush(); print(json.dumps(x), flush=True)
with ThreadPoolExecutor(24) as ex: list(ex.map(one, range(len(P))))
print(json.dumps({"n": len(R), "loops": sum(x["loop"] for x in R), "empty_at_limit": sum(x["answer_chars"] == 0 for x in R), "limit": sum(x["finish"] == "length" for x in R)}), flush=True)
