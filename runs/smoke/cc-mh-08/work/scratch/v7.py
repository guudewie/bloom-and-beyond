import math,os
import numpy as np
BUD=6250;PART=6926;N=4
T=float(os.environ.get('T','0.1'));AF=float(os.environ.get('AF','0.3'));K2=int(os.environ.get('K2','1'));STOP=0.9;STEP=10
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
    sz=(BUD-math.ceil(len(sh)/PART))*8;a=len(sh)//4-1-int(np.frombuffer(sh[:4],dtype='<u4')[0]) if len(sh)>=4 else 0;return a,sz-a
def inn(d,c):
    if len(d)==0: return np.zeros(len(c),bool)
    at=np.minimum(np.searchsorted(d,c),len(d)-1);return d[at]==c
def build(text,sh):
    st,A=parse(sh);a,b=sizes(sh);c=np.unique(codes_of(text))
    c=c[~inn(st,c)];ia=inn(A,c)
    bits=np.zeros(a+b,dtype=bool);h=(c*np.uint64(M))>>np.uint64(32)
    idx=np.searchsorted(A,c).astype(np.uint64) if len(A) else c
    pos=np.where(ia,idx,np.uint64(a)+h%np.uint64(b))
    bits[pos.astype(np.int64)]=True
    if K2:
        h2=(c*np.uint64(0xC2B2AE3D27D4EB4F))>>np.uint64(32)
        bits[(np.uint64(a)+h2[~ia]%np.uint64(b)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_S={}
def may_contain(sm,q,sh):
    if sh not in _S:
        st,A=parse(sh);_S[sh]=(frozenset(st.tolist()),frozenset(A.tolist()),{int(v):i for i,v in enumerate(A.tolist())})
    st,A=_S[sh][:2];a,b=sizes(sh);Ad=_S[sh][2]
    for i in range(len(q)-N+1):
        c=int.from_bytes(q[i:i+N],'little')
        if c in st: continue
        h=((c*M)%(1<<64))>>32
        p=Ad[c] if c in A else a+h%b
        if not (sm[p>>3]>>(p&7))&1: return False
        if K2 and c not in A:
            p=a+((((c*0xC2B2AE3D27D4EB4F)%(1<<64))>>32)%b)
            if not (sm[p>>3]>>(p&7))&1: return False
    return True
