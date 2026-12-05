"""Check every cell's `settings` of a harness config against an oMLX build's own validators, with no server.

Run with the build's python, so its model_settings and admin route request model are the ones imported:
  OMLX_PY -I research-threads/qwen4-mac/scripts/check-settings.py CONFIG --model-dir DIR \
      --model NAME [--model-map ARM=NAME ...]

A cell's arm is the part of its name before the first "/"; --model-map picks the model per arm, --model is the
default. Checked per cell: the admin PUT request model accepts the keys (the route returns 422 on an unknown key),
ModelSettings(**settings) passes its own __post_init__, validate_ane_prefill for the model's type, and, when
moe_expert_offload_enabled is set, the build's header-only eligibility check against the checkpoint.
Exit code 1 if any cell fails. A pass means these validators accept it; it does not mean the server loads it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--model-map", action="append", default=[])
    a = p.parse_args()

    from omlx.admin.routes import ModelSettingsRequest
    from omlx.model_settings import ModelSettings, validate_ane_prefill
    from omlx.patches.moe_offload_compat import moe_offload_compatibility

    by_arm = dict(m.split("=", 1) for m in a.model_map)
    failures = 0
    seen: set[tuple[str, str]] = set()
    for cell in yaml.safe_load(Path(a.config).read_text())["cells"]:
        arm = cell["name"].split("/")[0]
        model = by_arm.get(arm, a.model)
        settings = cell.get("settings") or {}
        key = (model, json.dumps(settings, sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        path = Path(a.model_dir) / model
        model_type = json.loads((path / "config.json").read_text()).get("model_type")
        problems = []
        try:
            ModelSettingsRequest(**settings)
            ModelSettings(**settings)
            if "qwen35_ane_prefill_enabled" in settings:
                validate_ane_prefill(settings, model_type)
            if settings.get("moe_expert_offload_enabled"):
                ok, reason = moe_offload_compatibility(path)
                if not ok:
                    problems.append(f"MoE expert offload: {reason}")
        except Exception as e:  # noqa: BLE001 - report every cell's reason
            problems.append(f"{type(e).__name__}: {str(e)[:160]}")
        print(("FAIL " if problems else "ok   ") + f"{arm} [{model}] " + "; ".join(problems))
        failures += bool(problems)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
