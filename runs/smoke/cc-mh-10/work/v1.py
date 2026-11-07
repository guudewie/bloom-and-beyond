import math,os
import numpy as np
BUDGET_BYTES=6250;PARTITIONS=6926;STEP=10;THR=0.9
FAM=eval(os.environ.get('FAM','[(4,1),(8,4)]'))  # (n, sample modulus); first family gets stoplist
M=np.uint64(0x9E3779B97F4A7C15);MI=0x9E3779B97F4A7C15
MASK=(1<<64)-1
def hashes(data,n):
    buf=np.frombuffer(data,dtype=np.uint8);w=len(buf)-n+1
    if w<=0: return np.zeros(0,np.uint64)
    h=np.zeros(w,np.uint64)
    with np.errstate(over='ignore'):
        for j in range(n):
            h=(h+np.uint64(1))*np.uint64(0xC2B2AE3D27D4EB4F)+buf[j:j+w].astype(np.uint64)
            h^=h>>np.uint64(29)
        h=h*M; h^=h>>np.uint64(32)
    return h
def hpy(q,n):
    h=0
    for b in q:
        h=((h+1)*0xC2B2AE3D27D4EB4F+b)&MASK
        h^=h>>29
    h=(h*MI)&MASK; h^=h>>32
    return h
def codes4(data):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-3,0)
    c=np.zeros(w,np.uint64)
    for j in range(4): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    s=[np.unique(codes4(t)) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    return g[c>=math.ceil(THR*len(s))].astype('<u4').tobytes()
def size_of(shared): return (BUDGET_BYTES-math.ceil(len(shared)/PARTITIONS))*8
def build(text,shared):
    size=size_of(shared);bits=np.zeros(size,bool)
    stop=np.frombuffer(shared,dtype='<u4').astype(np.uint64)
    for fi,(n,m) in enumerate(FAM):
        h=hashes(text,n)
        if fi==0 and n==4 and len(stop):
            c=codes4(text)
            at=np.minimum(np.searchsorted(stop,c),len(stop)-1)
            h=h[stop[at]!=c]
        if m>1: h=h[(h>>np.uint64(40))%np.uint64(m)==0]
        pos=((h*np.uint64(fi*2+1+0x51))>>np.uint64(7))%np.uint64(size) if False else (h>>np.uint64(3)+np.uint64(0))%np.uint64(size)
        bits[(pos+np.uint64(fi*7919))%np.uint64(size) if False else pos.astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_C={}
def plan(q,shared):
    key=(q,shared[:8],len(shared))
    if key in _C: return _C[key]
    if shared not in _S: _S[shared]=frozenset(np.frombuffer(shared,dtype='<u4').tolist())
    stop=_S[shared];size=size_of(shared);out=[]
    for fi,(n,m) in enumerate(FAM):
        for i in range(len(q)-n+1):
            g=q[i:i+n]
            if fi==0 and n==4 and int.from_bytes(g,'little') in stop: continue
            h=hpy(g,n)
            if m>1 and (h>>40)%m!=0: continue
            out.append((h>>3)%size)
    if len(_C)>5000:_C.clear()
    _C[key]=out;return out
_S={}
def may_contain(summary,query,shared):
    for p in plan(query,shared):
        if not (summary[p>>3]>>(p&7))&1: return False
    return True
