import re, os, sys, json, torch, vllm._C, vllm._C_stable_libtorch, vllm._moe_C_stable_libtorch, vllm._rocm_C  # noqa
root = os.path.dirname(vllm._C.__file__)
pat = re.compile(r"torch\.ops\.(_C|_moe_C|_rocm_C|_C_cache_ops|_C_custom_ar|_C_utils)\.([A-Za-z0-9_]+)")
refs = {}
for dp, _, fs in os.walk(root):
    for f in fs:
        if f.endswith(".py"):
            p = os.path.join(dp, f)
            for m in pat.finditer(open(p, errors="ignore").read()):
                refs.setdefault((m.group(1), m.group(2)), set()).add(os.path.relpath(p, root))
missing = []
for (ns, name), files in sorted(refs.items()):
    try: getattr(getattr(torch.ops, ns), name)
    except Exception: missing.append((ns, name, sorted(files)))
print("referenced", len(refs), "missing", len(missing))
for ns, n, f in missing: print(f"MISSING {ns}.{n}  <- {', '.join(f[:3])}")
