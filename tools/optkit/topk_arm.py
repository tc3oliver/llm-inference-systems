"""Make a config-copy arm of a checkpoint with a different routed top-k.

    python -m tools.optkit.topk_arm SRC DEST K

DEST holds symlinks to every file of SRC except config.json, which is a copy with
text_config.num_experts_per_tok = K. No weight is copied or touched.
"""

import json
import sys
from pathlib import Path


def make_arm(src: Path, dest: Path, k: int) -> None:
    src, dest = Path(src).resolve(), Path(dest)
    cfg = json.loads((src / "config.json").read_text())
    if not 1 <= k <= cfg["text_config"]["num_experts_per_tok"]:
        raise SystemExit(f"k={k} outside 1..{cfg['text_config']['num_experts_per_tok']}")
    dest.mkdir(parents=True)
    for p in src.iterdir():
        if p.name != "config.json":
            (dest / p.name).symlink_to(p)
    cfg["text_config"]["num_experts_per_tok"] = k
    (dest / "config.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    make_arm(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
