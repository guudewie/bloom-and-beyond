import math,os
import numpy as np
BUDGET_BYTES=6250; PARTITIONS=6926; STEP=10; N=4
THR=0.92; MID=float(os.environ.get('MID','0.3')); F=float(os.environ.get('F','0.15'))
def codes_of(data):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-N+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    s=[np.unique(codes_of(t)) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    stop=g[c>=math.ceil(THR*len(s))]
    mid=g[(c>=MID*len(s))&(c<math.ceil(THR*len(s)))]
    return np.array([len(stop)],'<u4').tobytes()+stop.astype('<u4').tobytes()+mid.astype('<u4').tobytes()
_P={}
def parse(sh):
    if sh not in _P:
        a=int(np.frombuffer(sh[:4],'<u4')[0])
        stop=np.frombuffer(sh[4:4+4*a],'<u4').astype(np.uint64)
        mid=np.frombuffer(sh[4+4*a:],'<u4').astype(np.uint64)
        _P[sh]=(stop,mid,frozenset(stop.tolist()),frozenset(mid.tolist()))
    return _P[sh]
M=0xFFFFFFFFFFFFFFFF; C=0x9E3779B97F4A7C15
def size_of(sh): return (BUDGET_BYTES-math.ceil(len(sh)/PARTITIONS))*8
def inset(c,arr):
    at=np.minimum(np.searchsorted(arr,c),len(arr)-1); return arr[at]==c
def build(text,sh):
    stop,mid,_,_=parse(sh); size=size_of(sh); s1=int(size*F); s2=size-s1
    c=np.unique(codes_of(text))
    c=c[~inset(c,stop)]
    m=inset(c,mid)
    h=((c*np.uint64(C))>>np.uint64(32))
    pos=np.where(m,h%np.uint64(s1),np.uint64(s1)+h%np.uint64(s2)).astype(np.int64)
    bits=np.zeros(size,bool); bits[pos]=True
    return np.packbits(bits,bitorder='little').tobytes()
def may_contain(summary,query,sh):
    _,_,ss,ms=parse(sh); size=size_of(sh); s1=int(size*F); s2=size-s1
    for i in range(len(query)-N+1):
        c=int.from_bytes(query[i:i+N],'little')
        if c in ss: continue
        h=((c*C)&M)>>32
        p=h%s1 if c in ms else s1+h%s2
        if not (summary[p>>3]>>(p&7))&1: return False
    return True
