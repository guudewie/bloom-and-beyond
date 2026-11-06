import math,os
import numpy as np
BUD=6250;PART=6926;N=4
LO=float(os.environ.get('LO','0.0'));HI=float(os.environ.get('HI','0.9'));STEP=10
def codes_of(data):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-N+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    s=[np.unique(codes_of(t)) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    n=len(s);m=(c>=max(2,math.ceil(LO*n)))&(c<=HI*n)
    return g[m].astype('<u8').tobytes()
def size(sh): return (BUD-math.ceil(len(sh)/PART))*8
def build(text,sh):
    sz=size(sh);d=np.frombuffer(sh,dtype='<u8');c=np.unique(codes_of(text))
    at=np.minimum(np.searchsorted(d,c),len(d)-1);c=c[d[at]==c]
    bits=np.zeros(sz,dtype=bool)
    bits[(((c*np.uint64(0x9E3779B97F4A7C15))>>np.uint64(32))%np.uint64(sz)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_S={}
def may_contain(sm,q,sh):
    if sh not in _S: _S[sh]=frozenset(np.frombuffer(sh,dtype='<u8').tolist())
    st=_S[sh];sz=size(sh)
    for i in range(len(q)-N+1):
        c=int.from_bytes(q[i:i+N],'little')
        if c not in st: continue
        p=(((c*0x9E3779B97F4A7C15)%(1<<64))>>32)%sz
        if not (sm[p>>3]>>(p&7))&1: return False
    return True
