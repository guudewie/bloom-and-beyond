import os,math,struct
import numpy as np
BUDGET=6250;PARTS=6926
STEP=10;N=4
HI=float(os.environ.get('HI','0.9'));DLO=float(os.environ.get('DLO','0.02'));DHI=float(os.environ.get('DHI','0.9'))
D=int(os.environ.get('D','20000'))
DL=eval(os.environ.get('DL','(5,6)'))
CEN=float(os.environ.get('CEN','0.5'))
def codes_of(data,n=N):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    sampled=[[np.unique(codes_of(t,n)) for n in (N,)+DL] for i,t in enumerate(parts) if i%STEP==0]
    S=len(sampled)
    g,c=np.unique(np.concatenate([s[0] for s in sampled]),return_counts=True);df=c/S
    stop=g[df>=HI]
    cand=[];sc=[]
    for k,n in enumerate(DL):
        g,c=np.unique(np.concatenate([s[k+1] for s in sampled]),return_counts=True);df=c/S
        ok=(df>=DLO)&(df<DHI)
        cand.append(g[ok]);sc.append(-np.abs(df[ok]-CEN))
    nn=np.concatenate([np.full(len(c),n) for c,n in zip(cand,DL)]);cc=np.concatenate(cand);ss=np.concatenate(sc)
    top=np.argsort(-ss,kind='stable')[:D]
    out=[np.sort(cc[top][nn[top]==n]) for n in DL]
    return struct.pack('<I',len(stop))+stop.astype('<u8').tobytes()+b''.join(struct.pack('<I',len(o))+o.astype('<u8').tobytes() for o in out)
def parse(sh):
    a,=struct.unpack_from('<I',sh);p=4
    stop=np.frombuffer(sh,'<u8',a,p);p+=8*a;ds=[]
    for n in DL:
        b,=struct.unpack_from('<I',sh,p);p+=4
        ds.append(np.frombuffer(sh,'<u8',b,p));p+=8*b
    return stop,ds
def isin(codes,arr):
    if len(arr)==0: return np.zeros(len(arr),bool)
    at=np.minimum(np.searchsorted(codes,arr),len(codes)-1);return codes[at]==arr
def build(text,sh):
    size=(BUDGET-math.ceil(len(sh)/PARTS))*8
    stop,ds=parse(sh)
    bits=np.zeros(size,dtype=bool);off=0
    for n,d in zip(DL,ds):
        bits[off:off+len(d)]=isin(np.unique(codes_of(text,n)),d);off+=len(d)
    codes=np.unique(codes_of(text))
    at=np.minimum(np.searchsorted(stop,codes),len(stop)-1);codes=codes[stop[at]!=codes]
    hs=size-off
    pos=((codes*np.uint64(0x9E3779B97F4A7C15))>>np.uint64(32))%np.uint64(hs)
    bits[off+pos.astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_C={}
def may_contain(summary,query,sh):
    if sh not in _C:
        stop,ds=parse(sh);d={};off=0
        for n,a in zip(DL,ds):
            for i,x in enumerate(a.tolist()): d[(n,x)]=off+i
            off+=len(a)
        _C[sh]=(frozenset(stop.tolist()),d,{},(BUDGET-math.ceil(len(sh)/PARTS))*8-off,off)
    stop,dic,qc,hs,off=_C[sh]
    req=qc.get(query)
    if req is None:
        req=[]
        for n in DL:
            for i in range(len(query)-n+1):
                j=dic.get((n,int.from_bytes(query[i:i+n],'little')))
                if j is not None: req.append(j)
        for i in range(len(query)-N+1):
            c=int.from_bytes(query[i:i+N],'little')
            if c in stop: continue
            req.append(off+((((c*0x9E3779B97F4A7C15)%(1<<64))>>32)%hs))
        qc[query]=req
    for j in req:
        if not (summary[j>>3]>>(j&7))&1: return False
    return True
