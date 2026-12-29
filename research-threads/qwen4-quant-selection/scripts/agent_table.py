"""Agent task outcomes per arm: agent_table.py <raw agent dir> <label> ...
Reads <dir>/<label>-<task>-<i>/{run.json,verify.txt,events.jsonl}. Pass = the graded suite has no failure or error.
Prints counts and medians only; no transcript text."""
import json, pathlib, re, statistics as st, sys
root, labels = pathlib.Path(sys.argv[1]), sys.argv[2:]
print("arm | task | pass/n | wall s median [min-max] | output tokens median | turns median")
for l in labels:
    for task in ("S-bugfix", "F-feature"):
        ok, wall, toks, turns = [], [], [], []
        for d in sorted(root.glob(f"{l}-{task}-*")):
            v = (d / "verify.txt").read_text() if (d / "verify.txt").exists() else "failed (not graded)"
            last = re.sub(r"\x1b\[[0-9;]*m", "", v).strip().splitlines()[-1] if v.strip() else "failed"
            ok.append(" passed" in last and "failed" not in last and "error" not in last)
            if (d / "run.json").exists():
                wall.append(float(json.loads((d / "run.json").read_text())["wall"]))
            for line in (d / "events.jsonl").read_text().splitlines() if (d / "events.jsonl").exists() else []:
                try: e = json.loads(line)
                except ValueError: continue
                if e.get("type") == "result":
                    toks.append((e.get("usage") or {}).get("output_tokens")); turns.append(e.get("num_turns"))
        if not ok: continue
        m = lambda x: "-" if not [v for v in x if v is not None] else round(st.median(v for v in x if v is not None), 1)
        print(f"{l} | {task} | {sum(ok)}/{len(ok)} | {m(wall)} [{min(wall, default=0):.0f}-{max(wall, default=0):.0f}] | {m(toks)} | {m(turns)}")
