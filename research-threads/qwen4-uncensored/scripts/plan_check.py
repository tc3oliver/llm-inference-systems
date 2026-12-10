"""Print the per-tensor quantization plan the oQe build will use, without quantizing anything.

Usage: plan_check.py SOURCE_DIR IMATRIX_NPZ OUT.json

Runs quantize_oq_streaming with the same arguments as build_oqe.py and stops the moment the byte-budgeted plan exists,
then writes {tensor path: [bits, group_size, mode]} for every planned tensor (None for tensors left unquantized).
Needs a cached imatrix (reuse is on) so no calibration runs; output goes to a throwaway directory removed afterwards.
"""
import json, shutil, sys, tempfile
import omlx.oq as oq

src, cache, out = sys.argv[1:4]


class Stop(Exception):
    pass


orig = oq._build_quant_plan
seen = {}


def capture(shapes, config, level, *a, **k):
    plan = orig(shapes, config, level, *a, **k)
    cfg = {**config, "_oq_boost_map": plan.boost_map}
    seen["plan"] = {p: list(oq._get_predicate_bits(f"{p}.weight", cfg, level, 64)) for p in shapes}
    seen["bpw"] = plan.effective_bpw
    raise Stop


oq._build_quant_plan = capture
tmp = tempfile.mkdtemp()
try:
    oq.quantize_oq_streaming(src, tmp + "/o", 4, preserve_mtp=True, trust_remote_code=True, enhanced=True, hadamard=False,
                             imatrix_cache_path=cache, imatrix_reuse_cache=True, imatrix_num_samples=1024, imatrix_seq_length=512)
except Stop:
    pass
finally:
    shutil.rmtree(tmp, ignore_errors=True)
json.dump({"effective_bpw": seen["bpw"], "tensors": seen["plan"]}, open(out, "w"), indent=0, sort_keys=True)
print("planned tensors", len(seen["plan"]), "bpw", seen["bpw"])
