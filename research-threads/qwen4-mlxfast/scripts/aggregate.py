"""Build the aggregate CSVs from server logs. Counts only; no request content.

aggregate.py traffic <log-dir> <until "YYYY-MM-DD HH:MM"> <out.csv>
aggregate.py pair <work-dir of pair.sh> <out.csv>
"""

import csv
import json
import re
import sys
from pathlib import Path

MTP = re.compile(
    r"MTP\[.*?tokens=(\d+) cycles=(\d+) .*?accept=(\d+)/(\d+).*?"
    r"backbone=([\d.]+)ms mtp=([\d.]+)ms sample=([\d.]+)ms cache=([\d.]+)ms"
)
STAGES = ("backbone_ms", "mtp_ms", "sample_ms", "cache_ms")
COPY = re.compile(r"\bcopy=(\d+)/(\d+) in (\d+)")
SHORT = re.compile(r"short=(\d+)/(\d+) in (\d+) wait=([\d.]+)")
DONE = re.compile(r"Chat completion: .*?(\d+) tokens in ([\d.]+)s .*?prompt: (\d+)")
RESTORE = re.compile(r"Prefix cache restore for .*?cached=(\d+) suffix=(\d+)")
BATCH = re.compile(r"MTP path activated for uid=\S+ .*batch=(\d+)")
LONG = 8000


def traffic(log_dir, until, out):
    done, c = [], dict.fromkeys(
        ("mtp_requests", "mtp_tokens", "mtp_cycles", "mtp_accepted", "mtp_drafted",
         "copy_accepted", "copy_drafted", "copy_cycles", "activations", "activations_batch_1",
         "long_restores", "long_cached_tokens", "long_uncached_tokens", *STAGES), 0)
    first = None
    for path in sorted(Path(log_dir).glob("server.log*")):
        for line in path.open(errors="replace"):
            stamp = line[:16]
            if not stamp.startswith("20") or stamp >= until:
                continue
            first = min(first or stamp, stamp)
            if m := DONE.search(line):
                done.append((int(m[3]), float(m[2]), int(m[1])))
            elif m := MTP.search(line):
                c["mtp_requests"] += 1
                for key, value in zip(("mtp_tokens", "mtp_cycles", "mtp_accepted", "mtp_drafted"), m.groups()[:4]):
                    c[key] += int(value)
                for key, value in zip(STAGES, m.groups()[4:]):
                    c[key] += float(value)
                if k := COPY.search(line):
                    for key, value in zip(("copy_accepted", "copy_drafted", "copy_cycles"), k.groups()):
                        c[key] += int(value)
            elif m := RESTORE.search(line):
                cached, suffix = int(m[1]), int(m[2])
                if cached + suffix > LONG:
                    c["long_restores"] += 1
                    c["long_cached_tokens"] += cached
                    c["long_uncached_tokens"] += suffix
            elif m := BATCH.search(line):
                c["activations"] += 1
                c["activations_batch_1"] += m[1] == "1"

    def quantile(i, q):
        values = sorted(r[i] for r in done)
        return values[int(q * (len(values) - 1))]

    long = [r for r in done if r[0] > LONG]
    row = {
        "first": first, "until": until, "completions": len(done),
        "prompt_p50": quantile(0, 0.5), "prompt_p99": quantile(0, 0.99), "output_p50": quantile(2, 0.5),
        "wall_s": round(sum(r[1] for r in done), 1), "long_completions": len(long),
        "long_wall_s": round(sum(r[1] for r in long), 1),
        **{k: round(v, 1) for k, v in c.items()},
    }
    write(out, [row])


def pair(work, out):
    rows, base = [], {}
    for order, (arm, flag) in enumerate((("a1", 0), ("b1", 1), ("b2", 1), ("a2", 0)), 1):
        requests = [json.loads(x) for x in (Path(work) / f"{arm}.jsonl").open()]
        hashes = {(r["file"], r["task"]): r["sha256"] for r in requests}
        base = base or hashes
        row = dict(order=order, arm=arm, short_copy=flag, requests=len(requests),
                   output_hash_equal_to_a1=sum(base[k] == v for k, v in hashes.items()),
                   output_tokens=0, cycles=0, **dict.fromkeys(STAGES, 0.0), short_accepted=0,
                   short_drafted=0, short_cycles=0, short_wait_ms=0.0,
                   wall_s=round(sum(r["wall_s"] for r in requests), 3))
        for line in (Path(work) / f"base-{arm}" / "logs" / "server.log").open(errors="replace"):
            if not (m := MTP.search(line)):
                continue
            row["output_tokens"] += int(m[1])
            row["cycles"] += int(m[2])
            for key, value in zip(STAGES, m.groups()[4:]):
                row[key] = round(row[key] + float(value), 1)
            if s := SHORT.search(line):
                row["short_accepted"] += int(s[1])
                row["short_drafted"] += int(s[2])
                row["short_cycles"] += int(s[3])
                row["short_wait_ms"] = round(row["short_wait_ms"] + float(s[4]), 1)
        rows.append(row)
    write(out, rows)


def write(out, rows):
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    {"traffic": traffic, "pair": pair}[sys.argv[1]](*sys.argv[2:])
