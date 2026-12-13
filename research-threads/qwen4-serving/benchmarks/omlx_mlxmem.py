"""`omlx serve` plus a thread that records MLX allocator use once a second (bench-run.sh, BENCH_MLXMEM=1).

Instrumentation only: the server code, settings and patches are the release's own. Writes
$OMLX_BASE_PATH/logs/mlxmem.jsonl with epoch time, active and cache bytes.
"""
import json
import os
import sys
import threading
import time

import mlx.core as mx


def record(path: str) -> None:
    with open(path, "a", buffering=1) as f:
        while True:
            f.write(json.dumps({"t": time.time(), "active": mx.get_active_memory(), "cache": mx.get_cache_memory()}) + "\n")
            time.sleep(1.0)


if __name__ == "__main__":
    log = os.path.join(os.environ["OMLX_BASE_PATH"], "logs", "mlxmem.jsonl")
    threading.Thread(target=record, args=(log,), daemon=True).start()
    from omlx.cli import main

    sys.argv[0] = "omlx"
    sys.exit(main())
