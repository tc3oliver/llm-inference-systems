import os
"""Row-cache hit-rate trace for the Qwen4 N-gram PLE table. env: MODEL_DIR, BENCH_CORPUS_DIR (zh.txt code.txt en.txt)."""
import sys,re,random,collections,numpy as np
MASK=(1<<64)-1; G=0x9E3779B97F4A7C15; M1=0xBF58476D1CE4E5B9; M2=0x94D049BB133111EB
def sm(v):
    v=(v+G)&MASK; v=((v^(v>>30))*M1)&MASK; v=((v^(v>>27))*M2)&MASK; return (v^(v>>31))&MASK
def isprime(n):
    if n<2:return False
    if n%2==0:return n==2
    i=3
    while i*i<=n:
        if n%i==0:return False
        i+=2
    return True
def nth_prime_after(s,c):
    p=s
    for _ in range(c):
        p+=1
        while not isprime(p):p+=1
    return p
V=248320;NG=3;HPN=8;SEED=1234;LAYER=0  # ple_layer_index of the single PLE layer (assumed 0)
base=SEED+10007*LAYER;mult=[]
half=max(1,((1<<63)-1)//V//2)
for i in range(NG): mult.append(2*(sm((base+G*(i+1))&MASK)%half)+1)
sizes=[nth_prime_after(10_000_000-1,LAYER*16+h+1) for h in range(16)]
offs=np.cumsum([0]+sizes[:-1]).astype(np.int64);sizes=np.array(sizes,dtype=np.int64)
def rows(tokens):
    t=np.array(tokens,dtype=np.int64); eos=248044
    sh=[t]+[np.concatenate([np.full(s,eos),t[:-s]]) for s in (1,2)]
    out=[]
    for ng in (2,3):
        st=(ng-2)*HPN; mixed=sh[0]*mult[0]
        for p in range(1,ng): mixed=np.bitwise_xor(mixed,sh[p]*mult[p])
        out.append(mixed[:,None]%sizes[None,st:st+HPN]+offs[None,st:st+HPN])
    return np.concatenate(out,axis=1)  # [T,16] global rows
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(os.environ['MODEL_DIR'],trust_remote_code=True)
corp={n:open(os.path.join(os.environ['BENCH_CORPUS_DIR'],f'{n}.txt'),encoding='utf8').read() for n in('zh','code','en')}
res={}
for n,txt in corp.items():
    ids=tok(txt[:600000])['input_ids']; R=rows(ids)
    half=len(ids)//2
    warm=R[:half].ravel(); test=R[half:].ravel()
    cnt=collections.Counter(warm.tolist())
    seen=set(cnt)
    top=sorted(cnt.items(),key=lambda x:-x[1])
    # hit rate of a frozen top-K row cache built on the first half, evaluated on the second; and LRU-ish "ever seen" bound
    tot=len(test); out=[n,len(ids),tot]
    for K in (10**4,10**5,10**6,10**7):
        S=set(r for r,_ in top[:K]); hit=np.fromiter((r in S for r in test.tolist()),bool,tot).mean(); out.append((K,round(float(hit),3)))
    out.append(('seen_any',round(float(np.fromiter((r in seen for r in test.tolist()),bool,tot).mean()),3)))
    # per-head split: bigram heads (0-7) vs trigram heads (8-15)
    T=R[half:]; 
    for name,sl in (('bi',slice(0,8)),('tri',slice(8,16))):
        S=set(r for r,_ in top[:10**6]); sub=T[:,sl].ravel().tolist(); out.append((name+'@1M',round(float(np.mean([r in S for r in sub])),3)))
    print(out,flush=True)
