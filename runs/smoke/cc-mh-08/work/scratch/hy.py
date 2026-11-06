import math,os
import numpy as np
BUD=6250;PART=6926;STEP=10;TH=0.9
F=float(os.environ.get('F','0.6'));W=int(os.environ.get('W','4'));N2=int(os.environ.get('N2','6'))
M=0x9E3779B97F4A7C15;M2=0xC2B2AE3D27D4EB4F;MASK=(1<<64)-1
def codes(data,N):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-N+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    s=[np.unique(codes(t,4)) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    return g[c>=math.ceil(TH*len(s))].astype('<u8').tobytes()
def sz(sh):
    t=(BUD-math.ceil(len(sh)/PART))*8;a=int(t*F);return a,t-a
def build(text,sh):
    a,b=sz(sh);d=np.frombuffer(sh,dtype='<u8');c=np.unique(codes(text,4))
    if len(d): at=np.minimum(np.searchsorted(d,c),len(d)-1);c=c[d[at]!=c]
    bits=np.zeros(a+b,dtype=bool)
    bits[(((c*np.uint64(M))>>np.uint64(32))%np.uint64(a)).astype(np.int64)]=True
    pr=codes(text,N2)*np.uint64(M2);n=len(pr)-W+1
    if n>0:
        m=pr[:n].copy()
        for k in range(1,W): m=np.minimum(m,pr[k:k+n])
        m=np.unique(m);bits[a+((m>>np.uint64(32))%np.uint64(b)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_S={}
def may_contain(sm,q,sh):
    if sh not in _S: _S[sh]=frozenset(np.frombuffer(sh,dtype='<u8').tolist())
    st=_S[sh];a,b=sz(sh)
    for i in range(len(q)-3):
        c=int.from_bytes(q[i:i+4],'little')
        if c in st: continue
        p=(((c*M)&MASK)>>32)%a
        if not (sm[p>>3]>>(p&7))&1: return False
    pr=[(int.from_bytes(q[i:i+N2],'little')*M2)&MASK for i in range(len(q)-N2+1)]
    for i in range(len(pr)-W+1):
        p=a+(min(pr[i:i+W])>>32)%b
        if not (sm[p>>3]>>(p&7))&1: return False
    return True
