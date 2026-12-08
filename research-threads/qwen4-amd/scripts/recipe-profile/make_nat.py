"""make_nat.py CORPUS_DIR OUT.jsonl -- the natural_text prompts: 100 windows of 4,200 characters, cut at random offsets (seed 0) from the
concatenated *.md files of CORPUS_DIR (this repository's own research notes). Nobody else's prompts are used. The file stays outside the repository."""
import glob, json, random, sys
src = "\n".join(open(f).read() for f in sorted(glob.glob(sys.argv[1] + "/*.md")))
rng = random.Random(0)
with open(sys.argv[2], "w") as f:
    for _ in range(100):
        o = rng.randrange(0, len(src) - 4200)
        f.write(json.dumps({"prompt": src[o:o + 4200]}) + "\n")
