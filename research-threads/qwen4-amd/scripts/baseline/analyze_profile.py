#!/usr/bin/env python3
"""Segment rocprofv3 kernel trace into scenarios (last N gaps>20ms segments) and aggregate by kernel / op.
usage: analyze_profile.py PROFILE_DIR   -> writes kernels.csv, ops.csv in PROFILE_DIR"""
import csv, json, re, sys, os, collections
d = sys.argv[1]
scen = [s["scenario"] for s in json.load(open(f"{d}/scenarios.json"))]
steps = {s["scenario"]: s["steps"] for s in json.load(open(f"{d}/scenarios.json"))}
rows = list(csv.DictReader(open(f"{d}/rocprof/k_kernel_trace.csv")))
rows.sort(key=lambda r: int(r["Start_Timestamp"]))
seg = [[rows[0]]]
for a, b in zip(rows, rows[1:]):
    if int(b["Start_Timestamp"]) - int(a["End_Timestamp"]) > 20_000_000: seg.append([])
    seg[-1].append(b)
seg = seg[-len(scen):]
OPS = [  # (op, regex) first match wins
 ("hc", r"gr_skinny_(down|up)_hc|_hc_|hyper|hc_combine|_mhc"),
 ("dense_gemm", r"wvSplitK|Cijk_|hipblas|tgemm|unquantized_gemm|ck_tile|skinny|Kernel_Mul|aiter.*gemm|gemm_a"),
 ("moe_gemm", r"fused_moe_kernel|fmoe|ck_moe|moe_ck|flydsl.*moe|moe.*gemm|2stage"),
 ("moe_other", r"moe::|moe_|topk_gating|topkGating|act_and_mul|silu_and_mul_per_block|_silu_mul_quant_sorted|per_token_group_quant|expert"),
 ("gdn", r"gated_delta|gdn|chunk_gla|chunk_local_cumsum|solve_tril|wy_fast|chunk_fwd|chunk_o|causal_conv1d|l2norm|recurrent|fla"),
 ("qsa", r"qsa|octave|indexer|sparse_attn|paged_mqa"),
 ("ple_embed", r"ple|ngram|embedding"),
 ("norm", r"rms_norm|rmsnorm|layer_norm|fused_add_rms|norm_quant|rsqrt"),
 ("sampler", r"sampl|argmax|topk_topp|top_k|penalt|gumbel"),
 ("rope_cache", r"rope|reshape_and_cache|cache_kernel|concat_and_cache"),
 ("elementwise", r"elementwise|vectorized|triton_poi|triton_red|triton_per|copyBuffer|FillFunctor|silu|sigmoid"),
]
def op_of(n):
    for op, rx in OPS:
        if re.search(rx, n, re.I): return op
    return "other"
out_k, out_o = [], []
for name, s in zip(scen, seg):
    tot = sum(int(r["End_Timestamp"]) - int(r["Start_Timestamp"]) for r in s)
    span = int(s[-1]["End_Timestamp"]) - int(s[0]["Start_Timestamp"])
    agg = collections.OrderedDict()
    for r in s:
        k = r["Kernel_Name"]; a = agg.setdefault(k, dict(n=0, ns=0, vgpr=r["VGPR_Count"], agpr=r["Accum_VGPR_Count"], sgpr=r["SGPR_Count"], lds=r["LDS_Block_Size"], scratch=r["Scratch_Size"], wg=f'{r["Workgroup_Size_X"]}x{r["Workgroup_Size_Y"]}x{r["Workgroup_Size_Z"]}', grid=f'{r["Grid_Size_X"]}x{r["Grid_Size_Y"]}x{r["Grid_Size_Z"]}'))
        a["n"] += 1; a["ns"] += int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
    ops = collections.Counter(); opn = collections.Counter()
    for k, a in agg.items(): ops[op_of(k)] += a["ns"]; opn[op_of(k)] += a["n"]
    for k, a in sorted(agg.items(), key=lambda x: -x[1]["ns"]):
        out_k.append(dict(scenario=name, steps=steps[name], kernel=k[:160], op=op_of(k), launches_per_step=a["n"] / steps[name], total_us_per_step=a["ns"] / 1e3 / steps[name], avg_us=a["ns"] / 1e3 / a["n"], pct_kernel_time=100 * a["ns"] / tot, vgpr=a["vgpr"], agpr=a["agpr"], sgpr=a["sgpr"], lds_bytes=a["lds"], scratch=a["scratch"], workgroup=a["wg"], grid=a["grid"]))
    for o, ns in ops.most_common():
        out_o.append(dict(scenario=name, op=o, launches_per_step=opn[o] / steps[name], us_per_step=ns / 1e3 / steps[name], pct_kernel_time=100 * ns / tot, kernel_time_per_step_us=tot / 1e3 / steps[name], span_per_step_us=span / 1e3 / steps[name], launches_total_per_step=len(s) / steps[name]))
for fn, rows_ in (("kernels.csv", out_k), ("ops.csv", out_o)):
    with open(f"{d}/{fn}", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_[0])); w.writeheader(); w.writerows(rows_)
print("ok", d)
