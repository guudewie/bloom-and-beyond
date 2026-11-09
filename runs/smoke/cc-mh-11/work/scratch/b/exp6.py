import os,math,struct
import numpy as np
BUDGET=6250;PARTS=6926
STEP=10;N=4
HI=float(os.environ.get('HI','0.8'))
DS=eval(os.environ.get('DS','{4:20000,6:5000}'));HB=eval(os.environ.get('HB','{4:20000,6:5000}'));HS=int(os.environ.get('HS','20000'));RANK=os.environ.get('RANK','v')   # n -> count
BAND=eval(os.environ.get('BAND','(0.02,0.8)'))
CEN=float(os.environ.get('CEN','0.5'))
LENS=sorted(DS)
def codes_of(data,n=N):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    sampled=[[np.unique(codes_of(t,n)) for n in LENS] for i,t in enumerate(parts) if i%STEP==0]
    S=len(sampled);out=[];stop=None
    for k,n in enumerate(LENS):
        g,c=np.unique(np.concatenate([s[k] for s in sampled]),return_counts=True);df=c/S
        if n==N: stop=g[df>=HI]
        ok=(df>=BAND[0])&(df<BAND[1]);gg=g[ok];d=df[ok]
        H=-(d*np.log2(d)+(1-d)*np.log2(1-d))
        sc=(1-d)/H if RANK=='v' else (-np.abs(d-CEN) if RANK=='c' else -d)
        o=np.argsort(-sc,kind='stable');cs=np.cumsum(H[o]);k=int(np.searchsorted(cs,HB[n]))
        out.append(np.sort(gg[o[:k]]))
    if stop is None: stop=np.zeros(0,np.uint64)
    return struct.pack('<I',len(stop))+stop.astype('<u8').tobytes()+b''.join(struct.pack('<I',len(o))+o.astype('<u8').tobytes() for o in out)
def parse(sh):
    a,=struct.unpack_from('<I',sh);p=4
    stop=np.frombuffer(sh,'<u8',a,p);p+=8*a;ds=[]
    for n in LENS:
        b,=struct.unpack_from('<I',sh,p);p+=4
        ds.append(np.frombuffer(sh,'<u8',b,p));p+=8*b
    return stop,ds
def isin(codes,arr):
    at=np.minimum(np.searchsorted(codes,arr),len(codes)-1);return codes[at]==arr
def build(text,sh):
    stop,ds=parse(sh)
    size=sum(len(d) for d in ds)+HS
    bits=np.zeros(size,dtype=bool);off=0
    for n,d in zip(LENS,ds):
        bits[off:off+len(d)]=isin(np.unique(codes_of(text,n)),d);off+=len(d)
    codes=np.unique(codes_of(text))
    for arr in [stop]+[d for n,d in zip(LENS,ds) if n==N]:
        if len(arr): at=np.minimum(np.searchsorted(arr,codes),len(arr)-1);codes=codes[arr[at]!=codes]
    hs=size-off
    pos=((codes*np.uint64(0x9E3779B97F4A7C15))>>np.uint64(32))%np.uint64(hs)
    bits[off+pos.astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_C={}
def may_contain(summary,query,sh):
    if sh not in _C:
        stop,ds=parse(sh);d={};off=0
        for n,a in zip(LENS,ds):
            for i,x in enumerate(a.tolist()): d[(n,x)]=off+i
            off+=len(a)
        _C[sh]=(frozenset(stop.tolist()),d,{},HS,off)
    stop,dic,qc,hs,off=_C[sh]
    req=qc.get(query)
    if req is None:
        req=[]
        for n in LENS:
            for i in range(len(query)-n+1):
                j=dic.get((n,int.from_bytes(query[i:i+n],'little')))
                if j is not None: req.append(j)
        for i in range(len(query)-N+1):
            c=int.from_bytes(query[i:i+N],'little')
            if c in stop or (N,c) in dic: continue
            req.append(off+((((c*0x9E3779B97F4A7C15)%(1<<64))>>32)%hs))
        qc[query]=req
    for j in req:
        if not (summary[j>>3]>>(j&7))&1: return False
    return True
