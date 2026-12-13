"""Offline replay of hot-cache admission/eviction policies on request records.

Block identity is rebuilt from request records (results/raw/*.jsonl): a prompt is a chain of 256-token blocks; blocks
under a group's shared prefix are shared by that class, the rest belong to the job; multi-turn jobs extend their own
chain. Every stored block is on SSD (write-through); the hot cache is a RAM copy that a policy admits and evicts.
Usage: python hot_cache_replay.py results/raw/<file>.jsonl [...]   (files are replayed back to back, content distinct)
"""
import json, sys, math, collections, itertools, random

BLOCK = 256
KV_BYTES_PER_TOKEN = 21.7e3          # measured (capacity-accounting.md)
BLOCK_BYTES = BLOCK * KV_BYTES_PER_TOKEN
PREFILL_TOK_S = 1450.0               # measured prefill throughput
SSD_GB_S = (1.0, 3.0)                # assumed restore bandwidth range, GB/s (not measured)


def load(paths):
    """-> list of (t, ns, req) sorted by time; ns separates files, t continues across files and steps."""
    out, base = [], 0.0
    for ns, p in enumerate(paths):
        steps = collections.OrderedDict()
        for line in open(p):
            r = json.loads(line)
            if r["record_type"] == "request" and r["status"] == "ok" and r["prompt_tokens"]:
                steps.setdefault(r["run_id"], []).append(r)
        for run, rs in steps.items():
            for r in rs:
                out.append((base + r["sent_s"], ns, r))
            base += max(r["sent_s"] + (r["e2e_s"] or 0) for r in rs) + 2.0
        base += 30.0
    out.sort(key=lambda x: x[0])
    return out


def blocks_of(ns, r):
    n = math.ceil(r["prompt_tokens"] / BLOCK)
    sp = r.get("shared_prefix_tokens") or 0
    scale = r["prompt_tokens"] / r["target_prompt_tokens"] if r["target_prompt_tokens"] and r["turn"] == 0 else None
    head = int(sp * (r.get("_scale") or scale or 1) / BLOCK)
    run = r["run_id"]
    return [((ns, run, r["cls"], "head", i) if i < head else (ns, run, r["cls"], r["job_seed"], i)) for i in range(n)]


class Policy:
    name = "?"
    def __init__(self, cap): self.cap = cap; self.d = collections.OrderedDict(); self.bytes = 0
    def hit(self, k, t): raise NotImplementedError
    def admit(self, k, t, ctx): raise NotImplementedError
    def shrink(self, cap): pass


class LRU(Policy):
    name = "LRU"
    def hit(self, k, t):
        if k in self.d: self.d.move_to_end(k); return True
        return False
    def admit(self, k, t, ctx):
        if k in self.d: self.d.move_to_end(k); return
        self.d[k] = 1; self.bytes += BLOCK_BYTES
        while self.bytes > self.cap and self.d: self.d.popitem(last=False); self.bytes -= BLOCK_BYTES
    def shrink(self, cap):
        self.cap = cap
        while self.bytes > self.cap and self.d: self.d.popitem(last=False); self.bytes -= BLOCK_BYTES


class LeafFirstLRU(LRU):
    """The shipped policy: global LRU, but a block whose child is resident is skipped (chains are evicted tail first)."""
    name = "LRU-leaf-first (current)"
    def __init__(self, cap): super().__init__(cap); self.child = collections.Counter()
    def admit(self, k, t, ctx):
        parent = ctx["parent"]
        if k in self.d: self.d.move_to_end(k); return
        self.d[k] = parent; self.bytes += BLOCK_BYTES
        if parent is not None: self.child[parent] += 1
        while self.bytes > self.cap and self.d:
            victim = next((x for x in self.d if self.child[x] == 0 and x != k), None) or next(iter(self.d))
            p = self.d.pop(victim); self.bytes -= BLOCK_BYTES
            if p is not None: self.child[p] -= 1
    shrink = lambda self, cap: setattr(self, "cap", cap)


class TwoQ(Policy):
    name = "2Q (25% probation FIFO, re-reference promotes)"
    def __init__(self, cap): super().__init__(cap); self.a1 = collections.OrderedDict(); self.am = collections.OrderedDict()
    @property
    def _n(self): return len(self.a1) + len(self.am)
    def hit(self, k, t):
        if k in self.am: self.am.move_to_end(k); return True
        if k in self.a1:
            del self.a1[k]; self.am[k] = 1; return True
        return False
    def admit(self, k, t, ctx):
        if k in self.am or k in self.a1: return
        self.a1[k] = 1
        self._fit()
    def _fit(self):
        limit = int(self.cap // BLOCK_BYTES)
        while self._n > limit:
            if len(self.a1) > max(1, limit // 4) or not self.am: self.a1.popitem(last=False)
            else: self.am.popitem(last=False)
        self.bytes = self._n * BLOCK_BYTES
    def shrink(self, cap): self.cap = cap; self._fit()


class TinyLFU(Policy):
    name = "W-TinyLFU (1% window, frequency-gated main)"
    def __init__(self, cap):
        super().__init__(cap); self.win = collections.OrderedDict(); self.main = collections.OrderedDict(); self.freq = collections.Counter(); self.ops = 0
    def _touch_freq(self, k):
        self.freq[k] += 1; self.ops += 1
        if self.ops > 20 * max(1, int(self.cap // BLOCK_BYTES)):
            self.freq = collections.Counter({a: b // 2 for a, b in self.freq.items() if b // 2}); self.ops = 0
    def hit(self, k, t):
        self._touch_freq(k)
        if k in self.main: self.main.move_to_end(k); return True
        if k in self.win: self.win.move_to_end(k); return True
        return False
    def admit(self, k, t, ctx):
        if k in self.main or k in self.win: return
        self._touch_freq(k)
        self.win[k] = 1
        limit = int(self.cap // BLOCK_BYTES); wmax = max(1, limit // 100)
        while len(self.win) > wmax:
            c, _ = self.win.popitem(last=False)
            if len(self.main) + len(self.win) < limit: self.main[c] = 1
            else:
                v = next(iter(self.main), None)
                if v is not None and self.freq[c] > self.freq[v]: self.main.popitem(last=False); self.main[c] = 1
        self.bytes = (len(self.main) + len(self.win)) * BLOCK_BYTES
    def shrink(self, cap):
        self.cap = cap; limit = int(cap // BLOCK_BYTES)
        while len(self.main) + len(self.win) > limit and self.main: self.main.popitem(last=False)
        self.bytes = (len(self.main) + len(self.win)) * BLOCK_BYTES


class SharedPriority(Policy):
    name = "shared-prefix priority (blocks used by >=2 jobs protected; else LRU)"
    def __init__(self, cap): super().__init__(cap); self.users = {}; self.prot = collections.OrderedDict(); self.rest = collections.OrderedDict()
    def hit(self, k, t):
        for d in (self.prot, self.rest):
            if k in d: d.move_to_end(k); return True
        return False
    def admit(self, k, t, ctx):
        if k in self.prot or k in self.rest: return
        shared = k[3] == "head" or ctx.get("seen_before")
        (self.prot if shared else self.rest)[k] = 1
        self._fit()
    def _fit(self):
        limit = int(self.cap // BLOCK_BYTES)
        while len(self.prot) + len(self.rest) > limit:
            (self.rest if self.rest else self.prot).popitem(last=False)
        self.bytes = (len(self.prot) + len(self.rest)) * BLOCK_BYTES
    def shrink(self, cap): self.cap = cap; self._fit()


class Adaptive(LeafFirstLRU):
    name = "LRU + pressure-adaptive cap (cap = min(cap, 53 GB - weights - live KV - 6 GB workspace))"


POLICIES = [LeafFirstLRU, LRU, TwoQ, TinyLFU, SharedPriority, Adaptive]


def replay(trace, pol_cls, cap_gb):
    cap = cap_gb * 1e9
    pol = pol_cls(cap)
    ssd = {}                                  # block -> parent (everything ever stored)
    seen_by = collections.defaultdict(set)    # block -> jobs that read it
    st = collections.Counter(); ram_area = 0.0; last_t = trace[0][0]; peak = 0
    reads_total = reads_ram = 0; admitted_reused = collections.Counter(); admitted = set(); reused_adm = set()
    inflight = []                             # (end_t, tokens)
    for t, ns, r in trace:
        inflight = [x for x in inflight if x[0] > t]
        live = sum(x[1] for x in inflight) * KV_BYTES_PER_TOKEN
        if pol_cls is Adaptive:
            pol.shrink(min(cap, max(0.0, 53e9 - 33e9 - live - 6e9)))
        ram_area += pol.bytes * (t - last_t); last_t = t; peak = max(peak, pol.bytes)
        chain = blocks_of(ns, r)
        job = (ns, r["run_id"], r["cls"], r["job_seed"])
        # prefix match against everything stored (SSD is the ground truth: write-through)
        m = 0
        while m < len(chain) and chain[m] in ssd: m += 1
        for k in chain[:m]:
            reads_total += 1
            if pol.hit(k, t): reads_ram += 1
            else:
                st["ssd_blocks"] += 1
                pol.admit(k, t, {"parent": ssd[k], "seen_before": len(seen_by[k]) >= 1})
            if k in admitted: reused_adm.add(k)
            seen_by[k].add(job)
        prev = chain[m - 1] if m else None
        for k in chain[m:]:                    # newly prefilled blocks are stored and offered to the cache
            ssd[k] = prev; seen_by[k].add(job); st["new_blocks"] += 1
            pol.admit(k, t, {"parent": prev, "seen_before": False}); admitted.add(k)
            prev = k
        inflight.append((t + (r["e2e_s"] or 1.0), r["prompt_tokens"] + (r["output_tokens"] or 0)))
        st["reprefill_tokens"] += (len(chain) - m) * BLOCK
    dur = trace[-1][0] - trace[0][0] or 1.0
    return {"policy": pol.name, "cap_gb": cap_gb, "ram_hit": reads_ram / reads_total if reads_total else None,
            "reads": reads_total, "ssd_gb": st["ssd_blocks"] * BLOCK_BYTES / 1e9,
            "avg_ram_gb": ram_area / dur / 1e9, "peak_ram_gb": peak / 1e9,
            "restore_s": tuple(st["ssd_blocks"] * BLOCK_BYTES / (g * 1e9) for g in SSD_GB_S),
            "reprefill_s": st["reprefill_tokens"] / PREFILL_TOK_S,
            "never_reused_admits": len(admitted - reused_adm) / max(1, len(admitted))}


if __name__ == "__main__":
    tr = load(sys.argv[1:])
    print(f"{len(tr)} requests, {tr[-1][0]-tr[0][0]:.0f} s, block {BLOCK} tokens = {BLOCK_BYTES/1e6:.1f} MB")
    for cap in (1, 2, 4, 8):
        for p in POLICIES:
            r = replay(tr, p, cap)
            print(f"cap {cap} GB | {r['policy'][:46]:46} ram_hit {r['ram_hit']:.3f} ssd_read {r['ssd_gb']:6.1f} GB "
                  f"avg_ram {r['avg_ram_gb']:.2f} peak {r['peak_ram_gb']:.2f} GB restore {r['restore_s'][1]:.1f}-{r['restore_s'][0]:.1f} s "
                  f"never-reused admits {r['never_reused_admits']:.2f} reprefill {r['reprefill_s']:.0f} s")


def stack_distances(trace):
    """LRU reuse (stack) distance in GB for every re-read block: distinct bytes touched since its previous touch."""
    ssd, order, dists = set(), collections.OrderedDict(), []
    for t, ns, r in trace:
        chain = blocks_of(ns, r); m = 0
        while m < len(chain) and chain[m] in ssd: m += 1
        for k in chain[:m]:
            ks = list(reversed(order))
            d = ks.index(k) if k in order else None   # O(n); traces are small
            dists.append(None if d is None else d * BLOCK_BYTES / 1e9)
            order.pop(k, None); order[k] = 1
        for k in chain[m:]:
            ssd.add(k); order.pop(k, None); order[k] = 1
    return dists


def report_stack(trace):
    d = stack_distances(trace)
    known = sorted(x for x in d if x is not None)
    print(f"re-read blocks {len(d)}; never in the LRU stack: {sum(x is None for x in d)}")
    for q in (0.5, 0.9, 0.95, 0.99, 1.0):
        print(f"  stack distance p{int(q*100)}: {known[min(len(known)-1, int(q*len(known)))]:.2f} GB")
