import math,os
import numpy as np
BUD=6250;PART=6926;N=4
CMIN=int(os.environ.get('CMIN','4'));AF=float(os.environ.get('AF','0.6'));STOP=0.9;STEP=int(os.environ.get('STEP','1'))
M=0x9E3779B97F4A7C15
def codes_of(data):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-N+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    gs=[];js=[];n=0
    for i,t in enumerate(parts):
        if i%STEP: continue
        u=np.unique(codes_of(t)).astype(np.uint32);gs.append(u);js.append(np.full(len(u),n,np.uint32));n+=1
    g=np.concatenate(gs);j=np.concatenate(js);del gs,js
    o=np.argsort(g,kind='stable');g=g[o];j=j[o]
    first=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]]);cnt=np.diff(np.r_[first,len(g)])
    rng=np.random.RandomState(1);perm=rng.permutation(n*8)[:n].astype(np.int64)  # random priorities
    pr=perm[j]
    mn=np.minimum.reduceat(pr,first)
    perm2=rng.permutation(n*8)[:n].astype(np.int64);mn2=np.minimum.reduceat(perm2[j],first)
    ug=g[first]
    stopm=cnt>=math.ceil(STOP*n)
    dm=(cnt>=CMIN)&~stopm
    # slot key = priority of argmin partition (random value)
    key=(mn[dm].astype(np.uint64)*np.uint64(1000003))^mn2[dm].astype(np.uint64)
    return (np.uint32(stopm.sum()).tobytes()+ug[stopm].astype('<u4').tobytes()
            +ug[dm].astype('<u4').tobytes()+(((key*np.uint64(M))>>np.uint64(40)) & np.uint64(0xFFFFFF)).astype('<u4').tobytes())
def parse(sh):
    k=int(np.frombuffer(sh[:4],dtype='<u4')[0]);x=np.frombuffer(sh[4:],dtype='<u4')
    r=len(x)-k;d=r//2
    return x[:k].astype(np.uint64),x[k:k+d].astype(np.uint64),x[k+d:].astype(np.uint64)
def sizes(sh):
    sz=(BUD-math.ceil(len(sh)/PART))*8;a=int(sz*AF);return a,sz-a
def lookup(d,c):
    if len(d)==0: return np.zeros(len(c),bool),np.zeros(len(c),np.int64)
    at=np.minimum(np.searchsorted(d,c),len(d)-1);return d[at]==c,at
def build(text,sh):
    st,D,K=parse(sh);a,b=sizes(sh);c=np.unique(codes_of(text))
    c=c[~lookup(st,c)[0]];ind,at=lookup(D,c)
    bits=np.zeros(a+b,dtype=bool);h=(c*np.uint64(M))>>np.uint64(32)
    pos=np.where(ind,K[at]%np.uint64(a),np.uint64(a)+h%np.uint64(b))
    bits[pos.astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_S={}
def may_contain(sm,q,sh):
    if sh not in _S:
        st,D,K=parse(sh);_S[sh]=(frozenset(st.tolist()),dict(zip(D.tolist(),K.tolist())))
    st,D=_S[sh];a,b=sizes(sh)
    for i in range(len(q)-N+1):
        c=int.from_bytes(q[i:i+N],'little')
        if c in st: continue
        if c in D: p=D[c]%a
        else: p=a+(((c*M)%(1<<64))>>32)%b
        if not (sm[p>>3]>>(p&7))&1: return False
    return True
