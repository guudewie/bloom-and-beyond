import os,math,struct
import numpy as np
BUDGET=6250;PARTS=6926
STEP=10
HI=float(os.environ.get('HI','0.8'))
CFG=eval(os.environ.get('CFG','[(4,1),(6,4)]'))   # (n, rate denom)
M=0xFFFFFFFFFFFFFFFF
C1=0x9E3779B97F4A7C15;C2=0xC2B2AE3D27D4EB4F
def codes_of(data,n):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def hmix(c,n):
    h=(c+np.uint64(n))*np.uint64(C1)
    h^=h>>np.uint64(29);h*=np.uint64(C2);h^=h>>np.uint64(32)
    return h
def pyh(c,n):
    h=((c+n)*C1)&M;h^=h>>29;h=(h*C2)&M;h^=h>>32;return h
def feats(text,stop):
    out=[]
    for n,r in CFG:
        c=np.unique(codes_of(text,n))
        h=hmix(c,n)
        if r>1: c,h=c[(h>>np.uint64(40))%np.uint64(r)==0],h[(h>>np.uint64(40))%np.uint64(r)==0]
        if n==CFG[0][0] and len(stop):
            at=np.minimum(np.searchsorted(stop,c),len(stop)-1);k=stop[at]!=c;h=h[k]
        out.append(h)
    return out
def train(parts):
    n0=CFG[0][0]
    sampled=[np.unique(codes_of(t,n0)) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(sampled),return_counts=True)
    return g[c>=HI*len(sampled)].astype('<u8').tobytes()
def build(text,sh):
    size=(BUDGET-math.ceil(len(sh)/PARTS))*8
    stop=np.frombuffer(sh,'<u8')
    bits=np.zeros(size,dtype=bool)
    for h in feats(text,stop): bits[(h%np.uint64(size)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_C={}
def may_contain(summary,query,sh):
    if sh not in _C: _C[sh]=(frozenset(np.frombuffer(sh,'<u8').tolist()),{},(BUDGET-math.ceil(len(sh)/PARTS))*8)
    stop,qc,size=_C[sh]
    req=qc.get(query)
    if req is None:
        req=[];n0=CFG[0][0]
        for n,r in CFG:
            for i in range(len(query)-n+1):
                c=int.from_bytes(query[i:i+n],'little')
                if n==n0 and c in stop: continue
                h=pyh(c,n)
                if r>1 and (h>>40)%r: continue
                req.append(h%size)
        qc[query]=req
    for j in req:
        if not (summary[j>>3]>>(j&7))&1: return False
    return True
