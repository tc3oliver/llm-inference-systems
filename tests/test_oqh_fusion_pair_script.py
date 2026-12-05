"""oqh-fusion-pair.sh gives each BUILDS entry its own server environment."""
import os
import stat
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "research-threads/qwen4-mac/scripts/oqh-fusion-pair.sh"

STUB = """#!/usr/bin/env bash
cat >/dev/null </dev/null 2>/dev/null || true
case "$*" in
  *"harness.server start"*) echo "start $OMLX_BIN ${OMLX_OQH_ACT_FOLD-unset}" >>"$STUB_LOG" ;;
esac
"""


def test_builds_entry_carries_its_own_server_env(tmp_path):
    uv = tmp_path / "uv"
    uv.write_text(STUB)
    uv.chmod(uv.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "STUB_LOG": str(log),
        "BUILDS": "a:binA:srcA: b:binB:srcB:-b:OMLX_OQH_ACT_FOLD=0",
        "OUT_DIR": str(tmp_path),
        "REV_E": "e",
        "REV_H": "h",
    }
    subprocess.run(["bash", str(SCRIPT)], env=env, check=True, stdin=subprocess.DEVNULL)
    starts = log.read_text().split("\n")[:-1]
    assert len(starts) == 6
    assert sorted(set(starts)) == ["start binA unset", "start binB 0"]
