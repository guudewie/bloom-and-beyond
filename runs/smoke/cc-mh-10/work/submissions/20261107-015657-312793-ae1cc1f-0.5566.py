import math,os,struct
import numpy as np
BUDGET=6250;PARTS=6926;STEP=int(os.environ.get('STEP',5))
HI=float(os.environ.get("HI",0.9))
A=float(os.environ.get('A',0.2));C4=int(os.environ.get('C4',10000))
EX=eval(os.environ.get('EX','[(5,0.05,6000),(6,0.1,2500),(10,0.03,10000)]'))  # (n, lo df, cap) exact families
MASK=(1<<64)-1
def keys(data,n):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-n+1,0)
    if n<=8:
        c=np.zeros(w,np.uint64)
        for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
        return c
    h=np.zeros(w,np.uint64)
    with np.errstate(over='ignore'):
        for j in range(n):
            h=(h+np.uint64(1))*np.uint64(0xC2B2AE3D27D4EB4F)+buf[j:j+w].astype(np.uint64)
            h^=h>>np.uint64(29)
    return h
def kpy(g):
    n=len(g)
    if n<=8: return int.from_bytes(g,'little')
    h=0
    for b in g:
        h=((h+1)*0xC2B2AE3D27D4EB4F+b)&MASK
        h^=h>>29
    return h
def comb(acc,buf):
    gs=np.concatenate([x[0] for x in buf]);os_=np.concatenate([x[1] for x in buf])
    if acc is not None:
        gs=np.concatenate([acc[0],gs]);os_=np.concatenate([acc[2],os_])
        cs=np.concatenate([acc[1],np.ones(len(gs)-len(acc[0]),np.int64)])
    else: cs=np.ones(len(gs),np.int64)
    o=np.argsort(gs,kind='stable');gs=gs[o];cs=cs[o];os_=os_[o]
    idx=np.flatnonzero(np.r_[True,gs[1:]!=gs[:-1]])
    return (gs[idx],np.add.reduceat(cs,idx),np.add.reduceat(os_,idx))
W=float(os.environ.get('W',0.0))
def pick(g,c,o,ns,lo,cap,hi=HI):
    df=c/ns
    m=(df>=lo)&(df<hi);ge=g[m];de=df[m];oe=o[m]
    if len(ge)>cap:
        sc=oe*(1-de)**W
        idx=np.argsort(-sc,kind='stable')[:cap];ge=ge[idx]
    return np.sort(ge)
def train(parts):
    ns=0;fam=[4]+[f[0] for f in EX]
    acc={n:None for n in fam};buf={n:[] for n in fam}
    for i,t in enumerate(parts):
        if i%STEP: continue
        ns+=1
        for n in fam: buf[n].append(np.unique(keys(t,n),return_counts=True))
        if len(buf[4])==30:
            for n in fam:
                acc[n]=comb(acc[n],buf[n]);buf[n]=[]
                if n>4 and len(acc[n][0])>3_000_000:
                    k=acc[n][1]>=2;acc[n]=(acc[n][0][k],acc[n][1][k],acc[n][2][k])
    for n in fam:
        if buf[n]: acc[n]=comb(acc[n],buf[n])
    g,c,o=acc[4];df=c/ns
    e4=pick(g,c,o,ns,A,C4)
    s4=np.sort(np.setdiff1d(g[df>=0.25],e4))
    es=[pick(*acc[n],ns,lo,cap,0.98) for n,lo,cap in EX]
    out=[struct.pack('<I',len(EX)+1),struct.pack('<II',len(s4),len(e4))]
    for (n,_,_),e in zip(EX,es): out.append(struct.pack('<II',n,len(e)))
    out+= [s4.astype('<u4').tobytes(),e4.astype('<u4').tobytes()]+[e.astype('<u8').tobytes() for e in es]
    return b''.join(out)
_P={}
def parse(shared):
    if shared in _P: return _P[shared]
    nf,=struct.unpack('<I',shared[:4]);o=4
    n4,m4=struct.unpack('<II',shared[o:o+8]);o+=8
    meta=[]
    for _ in range(nf-1):
        meta.append(struct.unpack('<II',shared[o:o+8]));o+=8
    s4=np.frombuffer(shared,'<u4',n4,o).astype(np.uint64);o+=4*n4
    e4=np.frombuffer(shared,'<u4',m4,o).astype(np.uint64);o+=4*m4
    es=[]
    for n,m in meta:
        es.append(np.frombuffer(shared,'<u8',m,o));o+=8*m
    tot=m4+sum(m for _,m in meta)
    size=(BUDGET-math.ceil(len(shared)/PARTS))*8
    bs=size-tot
    offs=[];cur=bs+m4
    for n,m in meta: offs.append(cur);cur+=m
    r=dict(s4=s4,e4=e4,es=es,meta=meta,bs=bs,m4=m4,offs=offs,
      d4={int(x):i for i,x in enumerate(e4.tolist())},ss=set(s4.tolist()),
      de=[{int(x):i for i,x in enumerate(e.tolist())} for e in es])
    _P.clear();_P[shared]=r;return r
def idx_in(arr,c):
    if len(arr)==0: return np.zeros(len(c),bool),np.zeros(len(c),np.int64)
    at=np.minimum(np.searchsorted(arr,c),len(arr)-1)
    return arr[at]==c,at
def build(text,shared):
    P=parse(shared);bs=P['bs']
    bits=np.zeros(bs+(P['offs'][-1]+len(P['es'][-1])-bs if P['es'] else P['m4']),bool)
    c4=np.unique(keys(text,4))
    inE,at=idx_in(P['e4'],c4);bits[bs+at[inE]]=True
    inS,_=idx_in(P['s4'],c4)
    rest=c4[~inE&~inS]
    pos=((rest*np.uint64(0x9E3779B97F4A7C15))>>np.uint64(32))%np.uint64(bs)
    bits[pos.astype(np.int64)]=True
    for (n,m),e,off in zip(P['meta'],P['es'],P['offs']):
        c=np.unique(keys(text,n));inE,at=idx_in(e,c);bits[off+at[inE]]=True
    return np.packbits(bits,bitorder='little').tobytes()
_Q={}
def may_contain(summary,query,shared):
    P=parse(shared);bs=P['bs']
    key=(query,shared)
    pl=_Q.get(key)
    if pl is None:
        pl=[];d4=P['d4'];ss=P['ss']
        for i in range(len(query)-3):
            c=int.from_bytes(query[i:i+4],'little')
            if c in d4: pl.append(bs+d4[c])
            elif c in ss: pass
            else: pl.append(((c*0x9E3779B97F4A7C15)%(1<<64)>>32)%bs)
        for (n,m),d,off in zip(P['meta'],P['de'],P['offs']):
            for i in range(len(query)-n+1):
                k=kpy(query[i:i+n])
                if k in d: pl.append(off+d[k])
        if len(_Q)>3000:_Q.clear()
        _Q[key]=pl
    for p in pl:
        if not (summary[p>>3]>>(p&7))&1: return False
    return True
