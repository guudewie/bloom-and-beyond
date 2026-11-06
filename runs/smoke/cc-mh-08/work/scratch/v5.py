import math,os
import numpy as np
BUD=6250;PART=6926;N=4
T=float(os.environ.get('T','0.1'));AF=float(os.environ.get('AF','0.3'));STOP=0.9;STEP=10
M=0x9E3779B97F4A7C15
def codes_of(data):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-N+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    s=[np.unique(codes_of(t)) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(s),return_counts=True);n=len(s)
    st=g[c>=math.ceil(STOP*n)];a=g[(c>=T*n)&(c<math.ceil(STOP*n))]
    return np.uint32(len(st)).tobytes()+st.astype('<u4').tobytes()+a.astype('<u4').tobytes()
def parse(sh):
    k=int(np.frombuffer(sh[:4],dtype='<u4')[0]);x=np.frombuffer(sh[4:],dtype='<u4')
    return x[:k].astype(np.uint64),x[k:].astype(np.uint64)
def sizes(sh):
    sz=(BUD-math.ceil(len(sh)/PART))*8;a=int(sz*AF);return a,sz-a
def inn(d,c):
    if len(d)==0: return np.zeros(len(c),bool)
    at=np.minimum(np.searchsorted(d,c),len(d)-1);return d[at]==c
def build(text,sh):
    st,A=parse(sh);a,b=sizes(sh);c=np.unique(codes_of(text))
    c=c[~inn(st,c)];ia=inn(A,c)
    c=np.where(ia,(c&np.uint64(0xFFFFFF))|np.uint64(1<<40),c)
    c=np.unique(c)
    bits=np.zeros(a+b,dtype=bool);h=(c*np.uint64(M))>>np.uint64(32)
    bits[(h%np.uint64(a+b)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_S={}
def may_contain(sm,q,sh):
    if sh not in _S:
        st,A=parse(sh);_S[sh]=(frozenset(st.tolist()),frozenset(A.tolist()))
    st,A=_S[sh];a,b=sizes(sh)
    for i in range(len(q)-N+1):
        c=int.from_bytes(q[i:i+N],'little')
        if c in st: continue
        if c in A: c=(c&0xFFFFFF)|(1<<40)
        h=((c*M)%(1<<64))>>32
        p=h%(a+b)
        if not (sm[p>>3]>>(p&7))&1: return False
    return True
