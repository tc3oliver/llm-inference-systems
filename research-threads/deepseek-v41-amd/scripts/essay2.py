"""How often a long answer goes wrong at 64 requests (steps above 48 rows): no answer within the limit, or a repeating tail.
384 different prompts, the same for every server, temperature 0. One JSON line a bad answer, one summary line."""
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL = "http://127.0.0.1:8000/v1/chat/completions"; HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
S = """thread scheduling|TCP congestion control|transaction isolation|loop optimization in compilers|garbage collection|crash-safe file systems|virtual memory|consensus protocols
branch prediction|cache coherence|public-key cryptography|B-trees|hash tables|regular expression engines|text search indexes|video compression
error-correcting codes|GPS positioning|jet engines|suspension bridges|nuclear reactors|battery chemistry|solar cells|steel making
plate tectonics|ocean currents|weather forecasting|volcanoes|glaciers|soil formation|the carbon cycle|earthquake engineering
the immune system|DNA replication|photosynthesis|vaccines|antibiotic resistance|the human eye|nerve signals|digestion
the Silk Road|the Industrial Revolution|the Roman Republic|the printing press|the Black Death|the Hanseatic League|the space race|the Suez Canal
central banks|inflation|insurance markets|supply chains|auctions|international trade|public debt|labour markets
orchestral music|Gothic architecture|oil painting|film editing|typography|the novel|theatre lighting|photography""".replace("\n", "|").split("|")
F = ["Write a detailed 2500-word essay on {}.", "Write a 2000-word beginner's guide to {}, with examples.", "Explain the history of {} in about 2500 words.",
     "Write a 2500-word critical analysis of the main open problems in {}.", "Write a 2000-word dialogue between a teacher and a student about {}.", "Write a 2500-word report on {} with numbered sections and a summary."]
P = [f.format(x) for f in F for x in S]  # 384 different prompts
def rep(t):
    t = t[-1500:]; g = [t[i:i + 20] for i in range(max(0, len(t) - 20))]
    return bool(g) and len(set(g)) / len(g) < 0.3
def one(i):
    b = {"model": "dsv41", "temperature": 0, "max_tokens": 6000, "messages": [{"role": "user", "content": P[i]}]}
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(b).encode(), HDR), timeout=900) as f: r = json.load(f)
    c = r["choices"][0]; m = c["message"]; a = m.get("content") or ""; h = m.get("reasoning") or m.get("reasoning_content") or ""
    return {"i": i, "tokens": r["usage"]["completion_tokens"], "finish": c["finish_reason"], "answer": len(a), "thought": len(h), "no_answer": not a, "repeats": rep(a or h), "tail": (a or h)[-160:]}
t = time.perf_counter()
with ThreadPoolExecutor(64) as ex: rs = list(ex.map(one, range(int(os.environ.get("ESSAYS", len(P))))))
for r in rs:
    if r["no_answer"] or r["repeats"]: print(json.dumps(r), flush=True)
n = sorted(r["tokens"] for r in rs)
print(json.dumps({"essays": len(rs), "no_answer": sum(r["no_answer"] for r in rs), "repeats": sum(r["repeats"] for r in rs), "at_limit": sum(r["finish"] == "length" for r in rs),
                  "tokens_median": n[len(n) // 2], "s": round(time.perf_counter() - t)}), flush=True)
