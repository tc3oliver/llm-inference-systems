"""Append one JSON line per second with the system page counters from vm_stat (ple-memory-pressure.md).

Usage: python vmsample.py <out.jsonl>. Runs until killed.
"""
import json
import re
import subprocess
import sys
import time

KEYS = {"Pages free": "free", "Pages active": "active", "Pages inactive": "inactive", "Pages wired down": "wired",
        "Pageins": "pageins", "Pageouts": "pageouts", "Swapins": "swapins", "Swapouts": "swapouts",
        "File-backed pages": "file_backed", "Pages occupied by compressor": "compressed"}

with open(sys.argv[1], "a") as out:
    while True:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        row = {"t": time.time(), "page_size": int(re.search(r"page size of (\d+)", text).group(1))}
        for line in text.splitlines():
            k, _, v = line.partition(":")
            if k.strip() in KEYS:
                row[KEYS[k.strip()]] = int(v.strip().rstrip("."))
        out.write(json.dumps(row) + "\n")
        out.flush()
        time.sleep(1)
