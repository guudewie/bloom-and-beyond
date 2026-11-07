import math,os
import numpy as np
BUDGET_BYTES=6250; PARTITIONS=6926; STEP=10
LENS={4:1.0,5:0.1}
DUP=5
THR=float('0.92')
K=int(os.environ.get('K','1'))
M64=(1<<64)-1
C1=0x9E3779B97F4A7C15; C2=0xC2B2AE3D27D4EB4F
def hpy(code,n):
    x=((code+n)*C1)&M64; x^=x>>29; x=(x*C2)&M64; x^=x>>32
    return x
def hnp(code,n):
    x=(code+np.uint64(n))*np.uint64(C1); x^=x>>np.uint64(29); x=x*np.uint64(C2); x^=x>>np.uint64(32)
    return x
def keys_of(data,n):
    buf=np.frombuffer(data,dtype=np.uint8); w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    h=hnp(c,n)
    rate=LENS[n]
    sel=(h>>np.uint64(40))&np.uint64(0xFFFFF) < np.uint64(int(rate*0x100000))
    h=h[sel]
    if n==DUP: h=np.concatenate([h,(h*np.uint64(C2))^(h>>np.uint64(17))])
    return h  # full 64-bit hash of selected
def all_keys(data):
    return np.unique(np.concatenate([keys_of(data,n) for n in LENS]))
def train(parts):
    s=[all_keys(t) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    stop=g[c>=math.ceil(THR*len(s))]
    return (stop>>np.uint64(32)).astype('<u4').tobytes()  # 32-bit stop hashes (sorted? ensure)
def size_of(shared): return (BUDGET_BYTES-math.ceil(len(shared)/PARTITIONS))*8
def build(text,shared):
    size=size_of(shared)
    k=all_keys(text)
    stop=np.unique(np.frombuffer(shared,dtype='<u4')).astype(np.uint64)
    if len(stop):
        hi=k>>np.uint64(32)
        at=np.minimum(np.searchsorted(stop,hi),len(stop)-1)
        k=k[stop[at]!=hi]
    bits=np.zeros(size,dtype=bool)
    for r in range(K):
        pos=((k&np.uint64(0xFFFFFFFF))*np.uint64(2654435761+2*r*7919)>>np.uint64(8))%np.uint64(size) if False else (((k>>np.uint64(0))&np.uint64(0xFFFFFFFF))+np.uint64(r)*np.uint64(0x9E3779B1))%np.uint64(size)
        bits[pos.astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_C={}
def plan(query,shared):
    key=(query,shared)
    if key in _C: return _C[key]
    if shared not in _C:
        _C[shared]=frozenset(np.frombuffer(shared,dtype='<u4').tolist())
    stop=_C[shared]; size=size_of(shared); out=[]
    for n,rate in LENS.items():
        for i in range(len(query)-n+1):
            h=hpy(int.from_bytes(query[i:i+n],'little'),n)
            if ((h>>40)&0xFFFFF) >= int(rate*0x100000): continue
            hs=[h]
            if n==DUP: hs.append(((h*C2)&M64)^(h>>17))
            for h in hs:
                if (h>>32) in stop: continue
                for r in range(K):
                    out.append(((h&0xFFFFFFFF)+r*0x9E3779B1)%size)
    _C[key]=out
    return out
def may_contain(summary,query,shared):
    for p in plan(query,shared):
        if not (summary[p>>3]>>(p&7))&1: return False
    return True
