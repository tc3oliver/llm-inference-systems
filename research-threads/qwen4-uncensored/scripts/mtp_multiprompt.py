"""Multi-prompt MTP test (RUNPLAN.md). Prompts are generated from seeds and never written; records hold numbers only.

    python mtp_multiprompt.py --arms A B C D --out OUT.jsonl [--per-kind 10] [--blocks 4]

Needs the OMLX_* environment of harness/settings.py and a running research server. For each block of prompts every (arm, setting) pair is
visited once, the visiting order rotated by block; a visit applies the setting, reloads the model, then sends the block's prompts one at a
time (greedy, 256 tokens, thinking off) and reads the one MTP log line each request produces.
"""
import argparse, json, random, sys, pathlib, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from harness import client as client_mod, mtp_log, server as server_mod, settings as settings_mod  # noqa: E402
from workloads.generator import make_prompt  # noqa: E402

SETTINGS = {"off": {"mtp_enabled": False, "mtp_adaptive_max_depth": None, "mtp_fixed_depth": None},
            "d1": {"mtp_enabled": True, "mtp_adaptive_max_depth": None, "mtp_fixed_depth": 1},
            "d2": {"mtp_enabled": True, "mtp_adaptive_max_depth": None, "mtp_fixed_depth": 2}}
BASE = {"trust_remote_code": True, "specprefill_enabled": False, "qwen4_ple_ssd_offload": False}
KINDS = ["code", "prose", "tool_json", "reasoning"]
WORDS = ["alder", "birch", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kestrel", "lumen"]


LONG = False  # --long: instructions that ask for more than 256 tokens, so every run reaches the cap


def tool_json(seed: int) -> str:
    r = random.Random(seed); rows = []
    for i in range(24):
        rows.append(json.dumps({"id": r.randint(1000, 9999), "name": f"{r.choice(WORDS)}_{r.choice(WORDS)}", "status": r.choice(["open", "closed", "pending"]),
                                "tags": r.sample(WORDS, 3), "metrics": {"count": r.randint(0, 500), "ratio": round(r.random(), 3)}}))
    return "\n".join(rows) + ("\n\nContinue the list with at least forty more records in exactly the same format. Output JSON lines only." if LONG else "\n\nContinue the list with five more records in exactly the same format. Output JSON lines only.")


def reasoning(seed: int) -> str:
    r = random.Random(seed); qs = []
    for i in range(14):
        a, b, c = r.randint(3, 40), r.randint(2, 9), r.randint(5, 60)
        qs.append(f"Problem {i + 1}: A depot holds {a} crates of {r.choice(WORDS)} tiles, each crate has {b} boxes and each box weighs {c} units. "
                  f"Total weight? Answer: {a * b * c}.")
    a, b, c = r.randint(3, 40), r.randint(2, 9), r.randint(5, 60)
    tail = (" Write out every step in full sentences, then write a long verification that re-derives the answer by a second method, then summarise "
            "the reasoning for a reader who has not seen the problem, in at least three hundred words." if LONG else "")
    return "\n".join(qs) + f"\n\nNow solve step by step: a depot holds {a} crates of {r.choice(WORDS)} tiles, each crate has {b} boxes and each box weighs {c} units, and {r.randint(2, 9)} crates are removed. What is the remaining weight?" + tail


def prompt(kind: str, seed: int) -> str:
    if kind in ("code", "prose"):
        text, _ = make_prompt(1024, kind=kind, seed=seed, approx=True)
        return text + ("\n\nContinue the module above. Write three more functions in the same style, each with a one-line docstring. Output code only."
                       if kind == "code" else "\n\nContinue the text above at length, in the same voice, for at least four hundred words.")
    return tool_json(seed) if kind == "tool_json" else reasoning(seed)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--arms", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--per-kind", type=int, default=10); p.add_argument("--blocks", type=int, default=4); p.add_argument("--seed", type=int, default=900)
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS)); p.add_argument("--long", action="store_true")
    a = p.parse_args()
    global LONG
    LONG = a.long
    cfg = settings_mod.load()
    prompts = [(k, j, prompt(k, a.seed + 100 * KINDS.index(k) + j)) for k in KINDS for j in range(a.per_kind)]
    random.Random(a.seed).shuffle(prompts)
    size = -(-len(prompts) // a.blocks)
    visits = [(m, s) for m in a.arms for s in a.settings]
    out = open(a.out, "a"); tail = mtp_log.MTPLogTail(cfg.server_log)
    for b in range(a.blocks):
        block = prompts[b * size:(b + 1) * size]; rot = b % len(visits)
        for model, setting in visits[rot:] + visits[:rot]:
            server_mod.apply_settings(cfg, {**BASE, **SETTINGS[setting]}, model=model)
            server_mod.reload_model(cfg, model=model)
            client_mod.run_chat([{"role": "user", "content": block[0][2]}], 16, model=model, cfg=cfg, stream=False,
                                extra_body={"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})  # uncounted warm-up after the reload
            for kind, j, text in block:
                tail.mark()
                rec = client_mod.run_chat([{"role": "user", "content": text}], 256, model=model, cfg=cfg, stream=True,
                                          extra_body={"temperature": 0, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}})
                m = tail.collect_one() if setting != "off" else None
                out.write(json.dumps({"model": model, "setting": setting, "block": b, "kind": kind, "j": j, "prompt_tokens": rec.get("prompt_tokens"),
                                      "output_tokens": rec.get("output_tokens"), "decode_tps": rec.get("decode_tps"),
                                      "accepted": m and m.accepted, "drafted": m and m.drafted, "cycles": m and m.cycles,
                                      "mtp_tokens": m and m.tokens, "copy_accepted": m and m.copy_accepted, "copy_drafted": m and m.copy_drafted,
                                      "copy_cycles": m and m.copy_cycles, "t": time.time()}) + "\n"); out.flush()


if __name__ == "__main__":
    main()
