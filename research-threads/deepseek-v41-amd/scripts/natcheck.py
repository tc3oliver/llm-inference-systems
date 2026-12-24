"""Repeats the long-essay check with several prompts; reports how often the answer is empty at the token limit.
Text goes to /tmp/natcheck.jsonl inside the container (copied out for local reading only)."""
import json, types
checks = types.ModuleType("checks")   # definitions only: the script body runs the whole gate
exec(open("/checks.py").read().split('chat("Hello", 32)')[0], checks.__dict__)
P = ["Write a detailed 2500-word essay on how operating systems schedule threads."] * 6 + [
     f"Write a detailed 2500-word essay on {t}." for t in ("how databases recover after a crash", "how compilers allocate registers",
     "how TCP controls congestion", "how garbage collectors work", "how file systems keep data consistent", "how CPUs predict branches")]
with open("/tmp/natcheck.jsonl", "w") as f:
    for i, p in enumerate(P):
        r = checks.chat(p, 6000); m = r["choices"][0]["message"]
        a, z = m.get("content") or "", m.get("reasoning") or m.get("reasoning_content") or ""
        f.write(json.dumps({"i": i, "reasoning": z, "answer": a}) + "\n")
        print(json.dumps({"i": i, "finish": r["choices"][0]["finish_reason"], "tokens": r["usage"]["completion_tokens"], "answer_chars": len(a),
              "reasoning_chars": len(z), "loop_answer": checks.degenerate(a), "loop_reasoning": checks.degenerate(z), "s": round(r["_s"], 1)}), flush=True)
