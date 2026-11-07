import math,os,struct
import numpy as np
BUDGET=6250;PARTS=6926;STEP=int(os.environ.get('STEP',5))
HI=0.9
A=float(os.environ.get('A',0.2));C4=int(os.environ.get('C4',8000))
B=float(os.environ.get('B',0.1));C6=int(os.environ.get('C6',8000))
def codes(data,n):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-n+1,0)
    c=np.zeros(w,np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def pick(g,c,ns,lo,cap):
    df=c/ns
    stop=g[df>=HI]
    m=(df>=lo)&(df<HI)
    ge=g[m];de=df[m]
    if len(ge)>cap:
        o=np.argsort(np.abs(de-0.5),kind='stable')[:cap];ge=ge[o]
    return np.sort(stop),np.sort(ge)
def count(parts,n,ns_cap=None):
    acc=None;ns=0;buf=[];tot=0
    def merge():
        nonlocal acc,buf
        if not buf: return
        g,c=np.unique(np.concatenate(buf),return_counts=True)
        if acc is None: acc=(g,c)
        else:
            gg=np.concatenate([acc[0],g]);cc=np.concatenate([acc[1],c])
            o=np.argsort(gg,kind='stable');gg=gg[o];cc=cc[o]
            first=np.r_[True,gg[1:]!=gg[:-1]]
            idx=np.flatnonzero(first)
            acc=(gg[idx],np.add.reduceat(cc,idx))
        buf=[]
    return acc
def train(parts):
    ac4=None;ac6=None;ns=0;b4=[];b6=[]
    def comb(acc,buf):
        g,c=np.unique(np.concatenate(buf),return_counts=True)
        if acc is None: return (g,c)
        gg=np.concatenate([acc[0],g]);cc=np.concatenate([acc[1],c])
        o=np.argsort(gg,kind='stable');gg=gg[o];cc=cc[o]
        idx=np.flatnonzero(np.r_[True,gg[1:]!=gg[:-1]])
        return (gg[idx],np.add.reduceat(cc,idx))
    for i,t in enumerate(parts):
        if i%STEP: continue
        ns+=1
        b4.append(np.unique(codes(t,4)));b6.append(np.unique(codes(t,6)))
        if len(b4)==40:
            ac4=comb(ac4,b4);b4=[]
            ac6=comb(ac6,b6);b6=[]
            # prune singleton 6-grams to save memory
            if len(ac6[0])>4_000_000:
                k=ac6[1]>=2;ac6=(ac6[0][k],ac6[1][k])
    if b4: ac4=comb(ac4,b4);ac6=comb(ac6,b6)
    s4,e4=pick(*ac4,ns,A,C4);s6,e6=pick(*ac6,ns,B,C6)
    s6=s6[:0]  # 6-gram stop not used
    return b''.join([struct.pack('<IIII',len(s4),len(e4),len(e6),0),s4.astype('<u4').tobytes(),e4.astype('<u4').tobytes(),e6.astype('<u8').tobytes()])
_P={}
def parse(shared):
    if shared in _P: return _P[shared]
    n4,m4,m6,_=struct.unpack('<IIII',shared[:16]);o=16
    s4=np.frombuffer(shared,'<u4',n4,o).astype(np.uint64);o+=4*n4
    e4=np.frombuffer(shared,'<u4',m4,o).astype(np.uint64);o+=4*m4
    e6=np.frombuffer(shared,'<u8',m6,o)
    size=(BUDGET-math.ceil(len(shared)/PARTS))*8
    r=(s4,e4,e6,size-m4-m6,m4,{int(x):i for i,x in enumerate(e4.tolist())},{int(x):i for i,x in enumerate(e6.tolist())},set(s4.tolist()))
    _P.clear();_P[shared]=r;return r
def idx_in(arr,c):
    at=np.minimum(np.searchsorted(arr,c),max(len(arr)-1,0))
    if len(arr)==0: return np.zeros(len(c),bool),at
    return arr[at]==c,at
def build(text,shared):
    s4,e4,e6,bs,m4,_,_,_=parse(shared)
    bits=np.zeros(bs+m4+len(e6),bool)
    c4=np.unique(codes(text,4))
    inE,at=idx_in(e4,c4);bits[bs+at[inE]]=True
    inS,_=idx_in(s4,c4)
    rest=c4[~inE&~inS]
    pos=((rest*np.uint64(0x9E3779B97F4A7C15))>>np.uint64(32))%np.uint64(bs)
    bits[pos.astype(np.int64)]=True
    c6=np.unique(codes(text,6))
    inE,at=idx_in(e6,c6);bits[bs+m4+at[inE]]=True
    return np.packbits(bits,bitorder='little').tobytes()
_Q={}
def may_contain(summary,query,shared):
    s4,e4,e6,bs,m4,d4,d6,ss=parse(shared)
    key=(query,shared)
    pl=_Q.get(key)
    if pl is None:
        pl=[]
        for i in range(len(query)-3):
            c=int.from_bytes(query[i:i+4],'little')
            if c in d4: pl.append(bs+d4[c])
            elif c in ss: pass
            else: pl.append(((c*0x9E3779B97F4A7C15)%(1<<64)>>32)%bs)
        for i in range(len(query)-5):
            c=int.from_bytes(query[i:i+6],'little')
            if c in d6: pl.append(bs+m4+d6[c])
        if len(_Q)>3000:_Q.clear()
        _Q[key]=pl
    for p in pl:
        if not (summary[p>>3]>>(p&7))&1: return False
    return True
