"""Repeats the five concurrent startup checks; a fresh first line keeps the long prompt out of the prefix cache.
Text goes to /tmp/gatecheck.jsonl inside the container (copied out for local reading only)."""
import json, os, types
from concurrent.futures import ThreadPoolExecutor
c = types.ModuleType("checks")   # definitions only: the script body runs the whole gate
exec(open("/checks.py").read().split('chat("Hello", 32)')[0], c.__dict__)
ESSAY = "Write a detailed 2500-word essay on how operating systems schedule threads."
def natural():
    r = c.chat(ESSAY, 6000); m = r["choices"][0]["message"]
    return r, m.get("content") or "", m.get("reasoning") or m.get("reasoning_content") or ""
def needle(rep):
    lines = [f"Copy {rep}."] + [f"Record {i}: shelf {i * 7 % 101} holds {i * 13 % 997} boxes." for i in range(2500)]
    lines.insert(801, "The access code for the archive is 60417.")
    return "60417" in c.answer(c.chat("\n".join(lines) + "\n\nWhat is the access code for the archive?", 2048))
with open("/tmp/gatecheck.jsonl", "w") as f, ThreadPoolExecutor(5) as ex:
    for rep in range(int(os.environ.get("REPS", 40))):
        jobs = [ex.submit(c.math), ex.submit(c.long_decode), ex.submit(natural), ex.submit(c.tool), ex.submit(needle, rep)]
        m, d, (r, a, z), t, n = [j.result() for j in jobs]
        f.write(json.dumps({"rep": rep, "reasoning": z, "answer": a}) + "\n"); f.flush()
        print(json.dumps({"rep": rep, "finish": r["choices"][0]["finish_reason"], "tokens": r["usage"]["completion_tokens"], "answer_chars": len(a),
              "reasoning_chars": len(z), "loop_answer": c.degenerate(a), "loop_reasoning": c.degenerate(z), "others_ok": [m[0], d[0], t[0], n]}), flush=True)
