#!/bin/zsh
# Final operating choice of scheduler.max_concurrent_requests: 2, 4, 8 on the release build, interleaved.
#   $GPU_FIFO benchmarks/mc_final.sh            (one production pause for the whole matrix)
# Each arm and round is a fresh server with an empty SSD cache; a round uses one seed for all arms; the order is a
# Latin square. A smoke run first proves the instrumentation works. An arm that loses requests, kills the server or
# reaches critical memory pressure is dropped from later rounds.
set -u
HERE=${0:A:h}
RAW=$HERE/../results/raw
STEPS=(sustained-mixed:8 agent-shared ctx-32k:8 mix-64k+7x16k)
export BENCH_MLXMEM=1
check() {  # check <jsonl> : non-zero if a memory safety problem shows
  /usr/bin/python3 -I -c '
import json,sys
S=[r for r in map(json.loads,open(sys.argv[1])) if r.get("record_type")=="summary"]
bad=[(r["scenario"],r["n_failed"],r["max_pressure_level"]) for r in S if r["n_failed"] or (r["max_pressure_level"] or 0)>=4]
missing=[r["scenario"] for r in S if not r.get("mlx_memory") or not (r.get("activity") or {}).get("polls")]
print("check", sys.argv[1].rsplit("/",1)[-1], "summaries", len(S), "unsafe", bad, "missing", missing)
sys.exit(2 if bad else 3 if missing or not S else 0)' $1
}
rm -f $RAW/mcf-smoke.jsonl
BENCH_SET="scheduler.max_concurrent_requests=4" $HERE/bench-run.sh mcf-smoke smoke-4k-c2 && check $RAW/mcf-smoke.jsonl || { echo "smoke failed; matrix not run"; exit 1; }
dropped=()
r=0
for order in "4 8 2" "2 4 8" "8 2 4"; do
  r=$((r+1))
  for mc in ${=order}; do
    (( ${dropped[(Ie)$mc]} )) && { echo "skip mc=$mc r$r (dropped)"; continue; }
    label=mcf-mc$mc-r$r
    echo "== $(date +%T) $label"
    BENCH_SET="scheduler.max_concurrent_requests=$mc" BENCH_SEED=$r $HERE/bench-run.sh $label $STEPS
    rc=$?
    check $RAW/$label.jsonl; c=$?
    if [ $c = 2 ] || [ $rc = 1 ]; then echo "DROP mc=$mc after $label (rc=$rc check=$c)"; dropped+=($mc); fi
  done
done
echo "== matrix done $(date +%T)"
