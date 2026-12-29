#!/bin/zsh
# Start a research oMLX on :18000, run scenarios against it, stop it. Meant to run under gpu-job.sh:
#   $GPU_JOB benchmarks/bench-run.sh <label> <scenario[:conc]>...
# Environment (all optional):
#   BENCH_RELEASE_DIR  release dir with .venv and state/ (default: production `current`)
#   BENCH_OMLX_SRC     source tree (git) of that build, recorded in the env record (default $REL/src)
#   BENCH_OMLX_BIN     alternate omlx binary (e.g. a worktree venv); settings still come from BENCH_RELEASE_DIR
#   BENCH_SET          space-separated settings.json overrides, e.g. "scheduler.max_concurrent_requests=8"
#   BENCH_MODEL_SET    space-separated model_settings overrides, e.g. "mtp_fixed_depth=2"
#   BENCH_PROD_ROOT, BENCH_SCRATCH, BENCH_MODEL_PATH, BENCH_GPU_JOB, BENCH_HOLD_MARKER: machine layout, set in the untracked local.env
#   BENCH_PORT         default 18000 (8000 is refused)
#   BENCH_MLXMEM=1     start the server through omlx_mlxmem.py, which records MLX active/cache memory
#   BENCH_SEED         prompt seed (default 1); arms of one comparison use the same seed, repeats differ
#   Steps besides scenarios: `checklist` (qualification checks) and `stability` (stability-mixed; BENCH_STAB_S shortens it).
#   BENCH_ATTACH_BASE  state dir of an already running server on $BENCH_PORT: test it instead of starting one (set BENCH_RELEASE_DIR to its release)
#   BENCH_KEEP_CACHE=1 keep the SSD prefix cache from an earlier run with the same label
# Output: results/raw/<label>.jsonl (appended), server log copied to $BASE/logs.
set -u
HERE=${0:A:h}
LABEL=${1:?label}; shift
[ $# -gt 0 ] || { echo "usage: $0 label scenario[:conc]..." >&2; exit 64; }
PORT=${BENCH_PORT:-18000}
[ "$PORT" = 8000 ] && { echo "refusing :8000" >&2; exit 64; }
# machine layout lives in the untracked local.env (DATA_POLICY: no machine paths in the repo)
_mp=${BENCH_MODEL_PATH:-}; [ -f $HERE/local.env ] && source $HERE/local.env; [ -n "$_mp" ] && BENCH_MODEL_PATH=$_mp  # a caller's model wins over local.env
PROD=${BENCH_PROD_ROOT:?set BENCH_PROD_ROOT (production oMLX root) in benchmarks/local.env}
SCRATCH=${BENCH_SCRATCH:?set BENCH_SCRATCH in benchmarks/local.env}
HOLD=${BENCH_HOLD_MARKER:-}
REL=${BENCH_RELEASE_DIR:-$PROD/$(/usr/bin/readlink $PROD/current)}
BIN=${BENCH_OMLX_BIN:-$REL/.venv/bin/omlx}
PY=${BENCH_PYTHON:-$REL/.venv/bin/python}
MODEL_PATH=${BENCH_MODEL_PATH:?set BENCH_MODEL_PATH (model directory) in benchmarks/local.env}
ATTACH=${BENCH_ATTACH_BASE:-}
BASE=${ATTACH:-$SCRATCH/base-$LABEL}
OUT=$HERE/../results/raw/$LABEL.jsonl
REPO=$(cd $HERE/../../.. && pwd)
mkdir -p $HERE/../results/raw
[ -n "$HOLD" ] && [ ! -e "$HOLD" ] && echo "note: production-hold marker absent" >&2
# BENCH_ATTACH_BASE=<state dir of an already running server on $PORT>: test that server (the built release) instead of
# starting one from a worktree. The server's settings, log and pid are read from there; its api key is copied into a mode-600
# temp file (never printed) and removed on exit. Set BENCH_RELEASE_DIR to that release (python, versions, src sha).
if [ -z "$ATTACH" ]; then
  /usr/sbin/lsof -nP -iTCP:$PORT -sTCP:LISTEN -t >/dev/null 2>&1 && { echo "port $PORT busy" >&2; exit 75; }
fi

free_gb=$(/bin/df -g "$SCRATCH" | /usr/bin/awk 'NR==2{print $4}')
[ "${free_gb:-0}" -lt "${BENCH_MIN_FREE_GB:-250}" ] && { echo "internal disk free ${free_gb} GB < ${BENCH_MIN_FREE_GB:-250}; refusing" >&2; exit 75; }
[ -z "$ATTACH" ] && [ -z "${BENCH_KEEP_CACHE:-}" ] && [ -d "$BASE/ssd-cache" ] && /bin/rm -rf "$BASE/ssd-cache"
SETS=(); for kv in ${=BENCH_SET:-}; do SETS+=(--set $kv); done
MSETS=(); for kv in ${=BENCH_MODEL_SET:-}; do MSETS+=(--model-set $kv); done
if [ -z "$ATTACH" ]; then "$PY" $HERE/prep_base.py $BASE --release-dir $REL --model-path $MODEL_PATH --port $PORT $SETS $MSETS || exit 1; fi

pid=; KEYF=$BASE/api-key
cleanup() {
  [ -n "$ATTACH" ] && { /bin/rm -f "$KEYF"; return; }
  if [ -n "$pid" ] && /bin/kill -0 $pid 2>/dev/null; then
    /bin/kill -TERM $pid
    for i in {1..60}; do /bin/kill -0 $pid 2>/dev/null || break; /bin/sleep 1; done
    /bin/kill -0 $pid 2>/dev/null && /bin/kill -KILL $pid
  fi
  # each run's SSD prefix cache is 10-30 GB; keep it only when asked
  [ -z "${BENCH_KEEP_CACHE:-}" ] && [ -d "$BASE/ssd-cache" ] && /bin/rm -rf "$BASE/ssd-cache"
}
trap cleanup EXIT INT TERM
if [ -n "$ATTACH" ]; then
  pid=$(/usr/sbin/lsof -nP -iTCP:$PORT -sTCP:LISTEN -t | /usr/bin/head -1)
  [ -n "$pid" ] || { echo "nothing listening on :$PORT to attach to" >&2; exit 75; }
  KEYF=$SCRATCH/attach-key-$LABEL; (umask 077; "$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]+"/settings.json"))["auth"]["api_key"])' $BASE > $KEYF)
else
  SERVE=("$BIN"); [ -n "${BENCH_MLXMEM:-}" ] && SERVE=("$PY" $HERE/omlx_mlxmem.py)
  OMLX_BASE_PATH=$BASE $SERVE serve --port $PORT > $BASE/logs/stdout.log 2>&1 &
  pid=$!
fi
for i in {1..300}; do
  [ "$(/usr/bin/curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:$PORT/health)" = 200 ] && break
  /bin/kill -0 $pid 2>/dev/null || { echo "server died at start; see $BASE/logs/stdout.log" >&2; exit 1; }
  /bin/sleep 1
done

cd $REPO
# one env record per label: versions, git sha, redacted effective settings
"$PY" - "$OUT" "$REL" "$BASE" "$MODEL_PATH" "$LABEL" "${BENCH_SET:-}" "${BENCH_MODEL_SET:-}" "${BENCH_OMLX_SRC:-$REL/src}" <<'PY'
import json, sys, platform, subprocess, importlib.metadata as m, pathlib
out, rel, base, model, label, sets, msets, src = sys.argv[1:]
v = {p: m.version(p) for p in ("omlx", "mlx", "mlx-lm", "mlx-vlm") if True}
g = lambda *a: subprocess.run(["git", "-C", src, *a], capture_output=True, text=True).stdout.strip() or None
sha, head = g("rev-parse", "HEAD"), g("log", "-1", "--format=%h %s")
rev = None
try:
    rev = next(l.split(":", 1)[1].strip() for l in open(model + "/REVISION-HPCP16.txt") if l.startswith("REVISION"))
except Exception:
    pass
s = json.load(open(base + "/settings.json"))
ms = json.load(open(base + "/model_settings.json"))
rec = {"record_type": "env", "label": label, "macos": platform.mac_ver()[0], "machine": platform.machine(), "versions": v,
       "omlx_src_sha": sha, "omlx_src_head": head, "omlx_bin_is_default": "BENCH_OMLX_BIN" not in __import__("os").environ, "attached": bool(__import__("os").environ.get("BENCH_ATTACH_BASE")), "model_revision": rev, "overrides": sets, "model_overrides": msets,
       "scheduler": s["scheduler"], "memory": s["memory"], "cache": {k: s["cache"].get(k) for k in s["cache"] if "dir" not in k},
       "model_settings": {k: (pathlib.PurePath(x).name if isinstance(x, str) and x.startswith("/") else x)
                          for k, x in next(iter(ms["models"].values())).items()}}
open(out, "a").write(json.dumps(rec) + "\n")
PY

LG=($PY $HERE/loadgen.py --model-dir $MODEL_PATH --api-key-file $KEYF --pid $pid --ssd-dir $BASE/ssd-cache
    --server-log $BASE/logs/server.log --url http://127.0.0.1:$PORT)
$LG --scenario warmup --out /dev/null --run-id warmup || { echo "warmup failed" >&2; exit 2; }
rc=0
for step in "$@"; do
  sc=${step%%:*}; c=
  [[ $step == *:* ]] && c=${step#*:}
  CARG=(); [ -n "$c" ] && CARG=(--concurrency $c)
  case $sc in
    checklist)  # qualification checklist (benchmarks/qual); one JSON line per check
      "$PY" $HERE/qual/qualify_checks.py --url http://127.0.0.1:$PORT --api-key-file $KEYF \
        --server-log $BASE/logs/server.log | tee -a ${OUT%.jsonl}.checklist.jsonl; [ ${pipestatus[1]} = 0 ] || rc=${pipestatus[1]} ;;
    stability)  # sustained mixed load; a watcher aborts (SIGTERM = graceful, records still written) on any engine error
      mark=$(/usr/bin/wc -c < $BASE/logs/server.log)
      DARG=(); [ -n "${BENCH_STAB_S:-}" ] && DARG=(--duration-s $BENCH_STAB_S)
      $LG --scenario stability-mixed $DARG --sample-every 30 --timeout 300 --out $OUT --run-id "$LABEL/stability" --seed ${BENCH_SEED:-1} &
      lgpid=$!
      while /bin/kill -0 $lgpid 2>/dev/null; do
        hit=$(/usr/bin/tail -c +$((mark+1)) $BASE/logs/server.log | /usr/bin/grep -m1 -E "Engine loop error|Error in batch generation|Traceback \(most recent call last\)")
        if [ -n "$hit" ] || ! /bin/kill -0 $pid 2>/dev/null; then
          reason="server process died"; [ -n "$hit" ] && reason="engine error in server log"
          echo "{\"record_type\": \"abort\", \"run_id\": \"$LABEL/stability\", \"reason\": \"$reason\"}" >> $OUT
          /bin/kill -TERM $lgpid 2>/dev/null; rc=3; break
        fi
        /bin/sleep 5
      done
      wait $lgpid; wrc=$?; [ $rc = 0 ] && rc=$wrc ;;
    *) $LG --scenario $sc $CARG --out $OUT --run-id "$LABEL/$step" --seed ${BENCH_SEED:-1} --seed-key "$step" || rc=$? ;;
  esac
done
exit $rc
