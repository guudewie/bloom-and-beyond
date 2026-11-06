import math,os
import numpy as np
BUD=6250;PART=6926;N=int(os.environ.get('NN','4'));W=int(os.environ.get('W','3'));STEP=10;TH=float(os.environ.get('TH','0.9'))
M=0x9E3779B97F4A7C15;MASK=(1<<64)-1;SENT=MASK
def codes_of(data):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-N+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    s=[np.unique(codes_of(t)) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    return g[c>=math.ceil(TH*len(s))].astype('<u8').tobytes()
def size(sh): return (BUD-math.ceil(len(sh)/PART))*8
def build(text,sh):
    sz=size(sh);c=codes_of(text);d=np.frombuffer(sh,dtype='<u8')
    pr=c*np.uint64(M)
    if len(d):
        at=np.minimum(np.searchsorted(d,c),len(d)-1);pr[d[at]==c]=np.uint64(SENT)
    n=len(pr)-W+1
    bits=np.zeros(sz,dtype=bool)
    if n>0:
        m=pr[:n].copy()
        for k in range(1,W): m=np.minimum(m,pr[k:k+n])
        m=np.unique(m);m=m[m!=np.uint64(SENT)]
        bits[((m>>np.uint64(32))%np.uint64(sz)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_S={}
def may_contain(sm,q,sh):
    if sh not in _S: _S[sh]=frozenset(np.frombuffer(sh,dtype='<u8').tolist())
    st=_S[sh];sz=size(sh)
    pr=[SENT if (c:=int.from_bytes(q[i:i+N],'little')) in st else (c*M)&MASK for i in range(len(q)-N+1)]
    for i in range(len(pr)-W+1):
        m=min(pr[i:i+W])
        if m==SENT: continue
        p=(m>>32)%sz
        if not (sm[p>>3]>>(p&7))&1: return False
    return True
