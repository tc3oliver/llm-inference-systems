"""zh-TW depth bridge (RUNPLAN.md, "Traditional Chinese depth bridge"). One arm, settings ar d1 d2 d3, three prompt groups in the same server hold.

    python zh_depth.py --arm MODEL --out OUT.jsonl [--seed 16100] [--blocks 2]

Groups (record `kind`): zh_tw_dflash (8 prompts from dflash_run.zh_tw), zh (4 prompts from screen_run.zh_prompt, the template used in screening),
zh_natural (4 short open questions written for this test, Traditional Chinese, not captured from anywhere). Records are `screen_run.py kinds` rows,
analysed with `screen_analyze.py kinds`. A prompt is valid only if every setting reached 256 tokens.
"""
import argparse, json, pathlib, random, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dflash_run, screen_run as sr  # noqa: E402
from harness import mtp_log, settings as settings_mod  # noqa: E402

NATURAL = ["請用繁體中文寫一篇約五百字的短文，介紹臺灣夜市文化的特色，以及其中最受歡迎的小吃。",
           "請以繁體中文解釋為什麼海水是鹹的，並說明鹽分如何隨著時間累積，內容要完整且淺顯易懂。",
           "請用繁體中文寫一封給朋友的信，分享你上週末到阿里山看日出的經過與感受。",
           "請以繁體中文說明如何準備一場三十分鐘的專題報告，從選題、蒐集資料到上臺練習，分步驟詳細說明。"]
assert not (set("".join(NATURAL)) & sr.SIMPLIFIED)

p = argparse.ArgumentParser(); p.add_argument("--arm", required=True); p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=16100); p.add_argument("--blocks", type=int, default=2)
a = p.parse_args(); cfg = settings_mod.load(); tail = mtp_log.MTPLogTail(cfg.server_log)
prompts = ([("zh_tw_dflash", j, dflash_run.zh_tw(a.seed + j)) for j in range(8)] + [("zh", j, sr.zh_prompt(a.seed + 100 + j)) for j in range(4)]
           + [("zh_natural", j, t) for j, t in enumerate(NATURAL)])
random.Random(a.seed).shuffle(prompts)
size = -(-len(prompts) // a.blocks); visits = ["ar", "d1", "d2", "d3"]
with open(a.out, "a") as out:
    for b in range(a.blocks):
        block = prompts[b * size:(b + 1) * size]; rot = b % len(visits)
        for setting in visits[rot:] + visits[:rot]:
            sr.setup(cfg, a.arm, setting)
            for kind, j, text in block:
                tail.mark()
                with sr.Footprint(sr.server_pid(cfg)) as fp:
                    rec, err = sr.chat(cfg, a.arm, text, 256)
                m = tail.collect_one() if rec and setting != "ar" else None
                out.write(json.dumps({"mode": "kinds", "model": a.arm, "setting": setting, "block": b, "kind": kind, "j": j, "error": err,
                                      **(sr.numbers(rec, m) if rec else {}), "footprint_peak_gb": fp.peak, "t": time.time()}) + "\n"); out.flush()
                sr.check({"error": err, "mode": "kinds"})
