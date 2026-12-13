import json, sys, mlx.core as mx
PATCHED = len(sys.argv) > 1 and sys.argv[1] == 'patched'  # 'patched': install the omlx capacity patch
if PATCHED:
    from omlx.patches.vlm_batch_kv_capacity import apply_batch_kv_capacity_patch
    apply_batch_kv_capacity_patch()
from mlx_lm.models.cache import BatchKVCache, KVCache
H,D,LAYERS=2,256,10  # Qwen4: 10 full-attention layers, 2 KV heads, head_dim 256, bf16
def mk(n):
    c=KVCache(); c.update_and_fetch(mx.zeros((1,H,n,D),mx.bfloat16),mx.zeros((1,H,n,D),mx.bfloat16)); return c
def meas(lens):
    mx.clear_cache(); mx.reset_peak_memory()
    base=mx.get_active_memory()
    b=BatchKVCache.merge([mk(n) for n in lens]); mx.eval(b.keys,b.values)
    padded=b.keys.nbytes+b.values.nbytes
    return padded*LAYERS, sum(lens)*H*D*2*2*LAYERS
def ext(old,new):
    a=BatchKVCache.merge([mk(n) for n in old]); b=BatchKVCache.merge([mk(new)]); mx.eval(a.keys,a.values,b.keys,b.values)
    mx.clear_cache(); mx.reset_peak_memory(); base=mx.get_active_memory()
    a.extend(b); mx.eval(a.keys,a.values)
    return (mx.get_peak_memory()-base)*LAYERS, (a.keys.nbytes+a.values.nbytes)*LAYERS
out=[]
for lens in ([4096]*4,[4096]*3+[100000],[2000,4000,8000,100000],[131072]*2+[4096]*2):
    p,r=meas(lens); out.append(dict(patched=PATCHED,kind="merge",lens=lens,padded_gb=p/2**30,ragged_gb=r/2**30,ratio=p/r))
for old,new in (([4096]*3,100000),([100000],4096),([30000]*3,30000)):
    pk,after=ext(old,new); out.append(dict(patched=PATCHED,kind="extend",old=old,new=new,peak_delta_gb=pk/2**30,after_gb=after/2**30))
for o in out: print(json.dumps(o))
