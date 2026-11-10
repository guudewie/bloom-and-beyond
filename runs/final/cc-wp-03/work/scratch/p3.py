# winnowing by rarity: for every window of W consecutive N-grams store the rarest one
import math, os
import numpy as np
BUDGET=6250; P=6926; STEP=10
N=int(os.environ.get('N','4')); W=int(os.environ.get('W','2')); TH=float(os.environ.get('TH','0.9'))
M64=(1<<64)-1; C1=0x9E3779B97F4A7C15
def codes(buf,n):
    w=max(len(buf)-n+1,0); h=np.zeros(w,dtype=np.uint64)
    for j in range(n): h|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return h
def train(parts):
    acc=[]; cnt=0
    for i,t in enumerate(parts):
        if i%STEP: continue
        cnt+=1; acc.append(np.unique(codes(np.frombuffer(t,np.uint8),N)))
    g,c=np.unique(np.concatenate(acc),return_counts=True)
    keep=c>=2
    g=g[keep]; c=np.minimum(c[keep]*255//cnt,255).astype(np.uint8)
    return g.astype('<u8').tobytes()+c.tobytes()
def parse(shared):
    n=len(shared)//9
    return np.frombuffer(shared,'<u8',n), np.frombuffer(shared,np.uint8,n,offset=8*n)
def rank(cs,g,c):
    i=np.searchsorted(g,cs); i[i>=len(g)]=0
    r=np.where(g[i]==cs,c[i],0).astype(np.uint64)
    # rank key: df class high bits, hash low bits
    return (r<<np.uint64(56)) | ((cs*np.uint64(C1))>>np.uint64(8)), r
def build(text,shared):
    g,c=parse(shared)
    size=(BUDGET-math.ceil(len(shared)/P))*8
    cs=codes(np.frombuffer(text,np.uint8),N)
    rk,r=rank(cs,g,c)
    if W>1:
        m=rk[:len(rk)-W+1].copy()
        for j in range(1,W): np.minimum(m,rk[j:j+len(m)],out=m)
        sel=np.unique(m)
    else: sel=np.unique(rk)
    sel=sel[(sel>>np.uint64(56))<int(TH*255)]
    bits=np.zeros(size,bool)
    bits[((sel*np.uint64(C1)>>np.uint64(20))%np.uint64(size)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_C={}
def qkeys(q,shared):
    k=(q,shared); r=_C.get(k)
    if r is None:
        if shared not in _C: _C[shared]=parse(shared)
        g,c=_C[shared]; size=(BUDGET-math.ceil(len(shared)/P))*8
        cs=codes(np.frombuffer(q,np.uint8),N)
        r=[]
        if len(cs)>=W:
            rk,_=rank(cs,g,c)
            m=rk[:len(rk)-W+1].copy()
            for j in range(1,W): np.minimum(m,rk[j:j+len(m)],out=m)
            sel=np.unique(m); sel=sel[(sel>>np.uint64(56))<int(TH*255)]
            r=[int(x) for x in ((sel*np.uint64(C1)>>np.uint64(20))%np.uint64(size))]
        r=tuple(r); _C[k]=r
    return r
def may_contain(s,q,shared):
    for p in qkeys(q,shared):
        if not (s[p>>3]>>(p&7))&1: return False
    return True
