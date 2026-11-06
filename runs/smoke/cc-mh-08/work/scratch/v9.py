import math,os
import numpy as np
BUD=6250;PART=6926;N=4
T=0.3;T2=float(os.environ.get('T2','0.08'));MF=float(os.environ.get('MF','0.5'));STOP=0.9;STEP=10
M=0x9E3779B97F4A7C15
def codes_of(data):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-N+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    s=[np.unique(codes_of(t)) for i,t in enumerate(parts) if i%STEP==0]
    g,c=np.unique(np.concatenate(s),return_counts=True);n=len(s)
    st=g[c>=math.ceil(STOP*n)];a=g[(c>=T*n)&(c<math.ceil(STOP*n))];m=g[(c>=T2*n)&(c<T*n)]
    return np.array([len(st),len(a)],'<u4').tobytes()+st.astype('<u4').tobytes()+a.astype('<u4').tobytes()+m.astype('<u4').tobytes()
def parse(sh):
    k,l=np.frombuffer(sh[:8],dtype='<u4');x=np.frombuffer(sh[8:],dtype='<u4').astype(np.uint64)
    return x[:k],x[k:k+l],x[k+l:]
def sizes(sh):
    sz=(BUD-math.ceil(len(sh)/PART))*8;_,A,_m=parse(sh);a=len(A);r=sz-a;m=int(r*MF);return a,m,r-m
def inn(d,c):
    if len(d)==0: return np.zeros(len(c),bool)
    at=np.minimum(np.searchsorted(d,c),len(d)-1);return d[at]==c
def build(text,sh):
    st,A,Mi=parse(sh);a,m,b=sizes(sh);c=np.unique(codes_of(text))
    c=c[~inn(st,c)];ia=inn(A,c);im=inn(Mi,c)&~ia
    h=(c*np.uint64(M))>>np.uint64(32)
    pos=np.where(ia,np.searchsorted(A,c).astype(np.uint64) if len(A) else c,np.where(im,np.uint64(a)+h%np.uint64(m),np.uint64(a+m)+h%np.uint64(b)))
    bits=np.zeros(a+m+b,dtype=bool);bits[pos.astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_S={}
def may_contain(sm,q,sh):
    if sh not in _S:
        st,A,Mi=parse(sh);_S[sh]=(frozenset(st.tolist()),{int(v):i for i,v in enumerate(A.tolist())},frozenset(Mi.tolist()))
    st,A,Mi=_S[sh];a,m,b=sizes(sh)
    for i in range(len(q)-N+1):
        c=int.from_bytes(q[i:i+N],'little')
        if c in st: continue
        h=((c*M)%(1<<64))>>32
        if c in A: p=A[c]
        elif c in Mi: p=a+h%m
        else: p=a+m+h%b
        if not (sm[p>>3]>>(p&7))&1: return False
    return True
