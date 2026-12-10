#!/usr/bin/env bash
# Sample host load every INTERVAL s (default 10) as JSONL: epoch, 1-min load, count of render-type processes, top 3 CPU consumers (names only).
#   host_load.sh OUT.jsonl      stop with kill; no arguments or paths are recorded
out="${1:?out}"; iv="${INTERVAL:-10}"
while :; do
  la=$(sysctl -n vm.loadavg | awk '{print $2}')
  top=$(ps -Ao pcpu=,comm= | sort -rn | head -3 | awk '{n=$2; for(i=3;i<=NF;i++) n=n" "$i; sub(".*/","",n); printf "%s%s:%s", (NR>1?",":""), n, $1}')
  rend=$(pgrep -f "chrome-headless-shell|remotion" | wc -l | tr -d " ")
  printf '{"t":%s,"load1":%s,"render_procs":%s,"top":"%s"}\n' "$(date +%s)" "$la" "${rend:-0}" "$top" >> "$out"
  sleep "$iv"
done
