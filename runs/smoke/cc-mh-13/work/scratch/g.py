import math,os
import numpy as np
BUDGET_BYTES=6250; PARTITIONS=6926; STEP=10
N=4; THR=float(os.environ.get('THR','0.9')); MINDF=int(os.environ.get('MINDF','4')); G=int(os.environ.get('G','5'))
NB=(BUDGET_BYTES-24)*8   # fixed bit count; assumes shared charge <=24 bytes
def codes_of(data):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-N+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    s=[np.unique(codes_of(t)) for i,t in enumerate(parts) if i%STEP==0]
    n=len(s)
    allc=np.concatenate(s); pid=np.repeat(np.arange(n),[len(x) for x in s])
    o=np.argsort(allc,kind='stable'); allc=allc[o]; pid=pid[o]
    g,st,cnt=np.unique(allc,return_index=True,return_counts=True)
    keep=(cnt>=MINDF)&(cnt<math.ceil(THR*n))
    # signature: first three partition ids
    def nth(k): return np.where(cnt>k,pid[np.minimum(st+k,len(pid)-1)],-1)
    g=g[keep]; sig=[nth(k)[keep] for k in range(3)]
    order=np.lexsort((sig[2],sig[1],sig[0]))
    g=g[order]; grp=(np.arange(len(g))//G)
    # shared: sorted by gram code: (code uint32, group uint16)
    stopg=np.unique(allc)[:0]
    o2=np.argsort(g); g=g[o2]; grp=grp[o2]
    # also stop list
    stop=np.unique(allc[np.isin(allc,g)==False])  # placeholder
    full,cn=np.unique(allc,return_counts=True)
    stop=full[cn>=math.ceil(THR*n)]
    return np.array([len(g),len(stop)],'<u4').tobytes()+g.astype('<u4').tobytes()+(grp%NB).astype('<u2').tobytes()+stop.astype('<u4').tobytes()
_P={}
def parse(sh):
    if sh not in _P:
        a,b=np.frombuffer(sh[:8],'<u4'); a=int(a);b=int(b)
        g=np.frombuffer(sh[8:8+4*a],'<u4').astype(np.uint64)
        gr=np.frombuffer(sh[8+4*a:8+6*a],'<u2').astype(np.int64)
        st=np.frombuffer(sh[8+6*a:],'<u4').astype(np.uint64)
        _P[sh]=(g,gr,st,{int(x):int(y) for x,y in zip(g,gr)},frozenset(st.tolist()))
    return _P[sh]
def pos_of(c,g,gr):
    at=np.minimum(np.searchsorted(g,c),len(g)-1)
    hit=g[at]==c
    h=((c*np.uint64(0x9E3779B97F4A7C15))>>np.uint64(32))%np.uint64(NB)
    return np.where(hit,gr[at],h.astype(np.int64))
def build(text,sh):
    g,gr,st,_,_=parse(sh)
    c=np.unique(codes_of(text))
    if len(st):
        at=np.minimum(np.searchsorted(st,c),len(st)-1); c=c[st[at]!=c]
    bits=np.zeros(NB,bool); bits[pos_of(c,g,gr)]=True
    out=np.packbits(bits,bitorder='little').tobytes()
    return out
def may_contain(summary,query,sh):
    g,gr,st,d,ss=parse(sh)
    for i in range(len(query)-N+1):
        c=int.from_bytes(query[i:i+N],'little')
        if c in ss: continue
        p=d.get(c)
        if p is None: p=(((c*0x9E3779B97F4A7C15)&((1<<64)-1))>>32)%NB
        if not (summary[p>>3]>>(p&7))&1: return False
    return True
