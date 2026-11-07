import math,os
import numpy as np
BUDGET_BYTES=6250; PARTITIONS=6926; STEP=10; N=4
THR=0.9; RARE=float(os.environ.get('RARE','0.03')); KR=int(os.environ.get('KR','2'))
def codes_of(data):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-N+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    s=[np.unique(codes_of(t)) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    stop=g[c>=math.ceil(THR*len(s))]
    rare=g[(c<=RARE*len(s))&(c>=2)]
    return np.array([len(stop)],'<u4').tobytes()+stop.astype('<u4').tobytes()+rare.astype('<u4').tobytes()
_P={}
def parse(sh):
    if sh not in _P:
        a=int(np.frombuffer(sh[:4],'<u4')[0])
        stop=np.frombuffer(sh[4:4+4*a],'<u4').astype(np.uint64)
        rare=np.frombuffer(sh[4+4*a:],'<u4').astype(np.uint64)
        _P[sh]=(stop,rare,frozenset(stop.tolist()),frozenset(rare.tolist()))
    return _P[sh]
M=0xFFFFFFFFFFFFFFFF
def size_of(sh): return (BUDGET_BYTES-math.ceil(len(sh)/PARTITIONS))*8
C=[0x9E3779B97F4A7C15,0xC2B2AE3D27D4EB4F,0x165667B19E3779F9]
def inset(c,arr):
    at=np.minimum(np.searchsorted(arr,c),len(arr)-1); return arr[at]==c
def build(text,sh):
    stop,rare,_,_=parse(sh); size=size_of(sh)
    c=np.unique(codes_of(text))
    if len(stop): c=c[~inset(c,stop)]
    bits=np.zeros(size,bool)
    for r in range(KR):
        cc=c if r==0 else c[inset(c,rare)]
        bits[(((cc*np.uint64(C[r]))>>np.uint64(32))%np.uint64(size)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
def may_contain(summary,query,sh):
    _,_,ss,rs=parse(sh); size=size_of(sh)
    for i in range(len(query)-N+1):
        c=int.from_bytes(query[i:i+N],'little')
        if c in ss: continue
        for r in range(KR if c in rs else 1):
            p=(((c*C[r])&M)>>32)%size
            if not (summary[p>>3]>>(p&7))&1: return False
    return True
