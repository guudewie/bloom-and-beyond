import os,math,struct
import numpy as np
BUDGET=6250;PARTS=6926
LENS=eval(os.environ.get('LENS','(4,)'))
STEP=10
LO=float(os.environ.get('LO','0'));HI=float(os.environ.get('HI','0.9'))
MODE=os.environ.get('MODE','a')
NB=int(os.environ.get('NB','49000'))
def codes_of(data,n):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    sampled=[[np.unique(codes_of(t,n)) for n in LENS] for i,t in enumerate(parts) if i%STEP==0]
    S=len(sampled);sel=[]
    for k,n in enumerate(LENS):
        g,c=np.unique(np.concatenate([s[k] for s in sampled]),return_counts=True)
        df=c/S
        sel.append((n,g,df))
    # global ranking
    allg=[];alls=[];alln=[]
    for n,g,df in sel:
        ok=(df>=LO)&(df<=HI)
        if MODE=='a': sc=-np.abs(df-0.5)   # entropy-ish
        elif MODE=='b': sc=-df              # rare first
        elif MODE=='c': sc=df*(1-df)/ (df+0.02)
        allg.append(g[ok]);alls.append(sc[ok]);alln.append(np.full(ok.sum(),n))
    g=np.concatenate(allg);s=np.concatenate(alls);nn=np.concatenate(alln)
    top=np.argsort(-s,kind='stable')[:NB]
    out=[]
    for n in LENS:
        m=nn[top]==n;out.append(np.sort(g[top][m]))
    b=b''.join(struct.pack('<IB',len(o),n)+o.astype('<u8').tobytes() for n,o in zip(LENS,out))
    return b
def parse(sh):
    r=[];p=0;
    while p<len(sh):
        l,n=struct.unpack_from('<IB',sh,p);p+=5
        r.append((n,np.frombuffer(sh,dtype='<u8',count=l,offset=p)));p+=8*l
    return r
def build(text,sh):
    size=(BUDGET-math.ceil(len(sh)/PARTS))*8
    bits=np.zeros(size,dtype=bool);off=0
    for n,g in parse(sh):
        if len(g):
            u=np.unique(codes_of(text,n));at=np.minimum(np.searchsorted(u,g),len(u)-1)
            bits[off:off+len(g)]=u[at]==g
        off+=len(g)
    return np.packbits(bits,bitorder='little').tobytes()
_C={}
def may_contain(summary,query,sh):
    if sh not in _C:
        d={};off=0
        for n,g in parse(sh):
            for i,x in enumerate(g.tolist()): d[(n,x)]=off+i
            off+=len(g)
        _C[sh]=(d,{})
    d,qc=_C[sh]
    req=qc.get(query)
    if req is None:
        req=[]
        for n in set(k[0] for k in d) if False else LENS:
            for i in range(len(query)-n+1):
                j=d.get((n,int.from_bytes(query[i:i+n],'little')))
                if j is not None: req.append(j)
        qc[query]=req
    for j in req:
        if not (summary[j>>3]>>(j&7))&1: return False
    return True
