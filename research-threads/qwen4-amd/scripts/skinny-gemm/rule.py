"""Per-decode-step dense-GEMM time under (a) vLLM's current gfx942 dispatch and (b) candidate rules, from the
sweep rows. Calls per step from shapes-mtp0 (decode, batch-independent)."""
import json, collections, sys
rows = []
for f in sys.argv[1:]:
    rows += [json.loads(l) for l in open(f) if '"gemm"' in l]
bad = {(r['shape'], r['N_tokens'], r['kernel']) for r in rows if r['error']}
t = collections.defaultdict(dict)
for r in rows:
    if r['us_per_call']: t[(r['shape'], r['N_tokens'])][r['kernel']] = r['us_per_call']
calls = {r['shape']: r['calls_per_token'] for r in rows}
dims = {r['shape']: (r['M_out'], r['K']) for r in rows}
Ns = sorted({r['N_tokens'] for r in rows})
LDS = 32768

def cur(sh, N):
    d = t[(sh, N)]
    return d['vllm_wvsplitk'] if N <= 5 else d['hipblaslt']

def tile(N):
    return "wvsk_y1u4" if N <= 4 else ("wvsk_y1u2" if N <= 8 else "wvsk_y1u1")

def rule(sh, N, nmax_small=8, nmax_big=6, big=8 << 20, keep_cur_le5=True):
    M, K = dims[sh]; d = t[(sh, N)]
    fits = K * N <= LDS
    if N <= 5:
        if not fits:            # K*N over LDS: hipBLASLt (only K=8192 shapes here)
            return d['hipblaslt']
        return d[tile(N)] if not keep_cur_le5 else min(d['vllm_wvsplitk'], d[tile(N)]) if False else d[tile(N)]
    nmax = nmax_small if M * K <= big else nmax_big
    if N <= nmax and fits and K >= 512:
        return d[tile(N)]
    return d['hipblaslt']

def oracle(sh, N):
    d = {k: v for k, v in t[(sh, N)].items() if (sh, N, k) not in bad}
    return min(d.values())

print(f"{'N':>3} {'current':>8} {'rule':>8} {'oracle':>8}  rule gain")
for N in Ns:
    c = sum(calls[s] * cur(s, N) for s in calls)
    r = sum(calls[s] * rule(s, N) for s in calls)
    o = sum(calls[s] * oracle(s, N) for s in calls)
    print(f"{N:3d} {c:8.0f} {r:8.0f} {o:8.0f}  {100 * (1 - r / c):5.1f}%")
    if "-v" in sys.argv[0:0]: pass
# per-shape losses of the rule vs current
for N in Ns:
    worse = [(s, round(rule(s, N) - cur(s, N), 2)) for s in calls if rule(s, N) > cur(s, N) * 1.02]
    if worse: print("rule slower than current at N", N, worse)
