import math, os
import numpy as np
BUDGET=6250; P=6926; STEP=10
TH4=0.9
DL=[int(x) for x in os.environ.get('DL','16').split(',')]   # dictionary gram lengths
DT=[float(x) for x in os.environ.get('DT','0.2').split(',')]  # df thresholds
M64=(1<<64)-1; C1=0x9E3779B97F4A7C15; HM=0x100000001B3
def codes4(buf):
    w=max(len(buf)-3,0); h=np.zeros(w,dtype=np.uint32)
    for j in range(4): h|=buf[j:j+w].astype(np.uint32)<<np.uint32(8*j)
    return h
def hgrams(buf,n):
    w=len(buf)-n+1
    if w<=0: return np.zeros(0,np.uint64)
    h=np.full(w,n,dtype=np.uint64)
    for j in range(n): h=h*np.uint64(HM)+buf[j:j+w].astype(np.uint64)+np.uint64(1)
    return h
def train(parts):
    a4=[]; ad={n:[] for n in DL}; cnt=0
    for i,t in enumerate(parts):
        if i%STEP: continue
        cnt+=1; b=np.frombuffer(t,np.uint8)
        a4.append(np.unique(codes4(b)))
        for n in DL: ad[n].append(np.unique(hgrams(b,n)))
    g,c=np.unique(np.concatenate(a4),return_counts=True); stop=g[c>=math.ceil(TH4*cnt)].astype('<u4')
    dicts=[]
    for n,th in zip(DL,DT):
        g,c=np.unique(np.concatenate(ad[n]),return_counts=True); ad[n]=None
        dicts.append(g[c>=math.ceil(th*cnt)].astype('<u8'))
    hdr=np.array([len(stop)]+[len(d) for d in dicts],dtype='<u4')
    return hdr.tobytes()+stop.tobytes()+b''.join(d.tobytes() for d in dicts)
_P={}
def parse(shared):
    r=_P.get(shared)
    if r is None:
        hdr=np.frombuffer(shared,'<u4',1+len(DL)); o=4*(1+len(DL))
        stop=np.frombuffer(shared,'<u4',int(hdr[0]),o); o+=4*int(hdr[0])
        dicts=[]; base=0; bases=[]
        for i in range(len(DL)):
            d=np.frombuffer(shared,'<u8',int(hdr[1+i]),o); o+=8*int(hdr[1+i]); dicts.append(d); bases.append(base); base+=len(d)
        nbits=base; nbytes=(nbits+7)//8
        size=(BUDGET-math.ceil(len(shared)/P)-nbytes)*8
        r=(stop,dicts,bases,nbytes,size,frozenset(stop.tolist()),[{int(x):j for j,x in enumerate(d)} for d in dicts])
        _P[shared]=r
    return r
def build(text,shared):
    stop,dicts,bases,nbytes,size,_,_=parse(shared)
    b=np.frombuffer(text,np.uint8)
    bm=np.zeros(nbytes*8,bool)
    for n,d,base in zip(DL,dicts,bases):
        if len(d)==0: continue
        h=np.unique(hgrams(b,n)); i=np.searchsorted(d,h); i[i>=len(d)]=0
        bm[base+i[d[i]==h]]=True
    cs=np.unique(codes4(b)); cs=cs[~np.isin(cs,stop)]
    bits=np.zeros(size,bool)
    bits[((cs.astype(np.uint64)*np.uint64(C1)>>np.uint64(32))%np.uint64(size)).astype(np.int64)]=True
    return np.packbits(bm,bitorder='little').tobytes()+np.packbits(bits,bitorder='little').tobytes()
_C={}
def qkeys(q,shared):
    k=(q,shared); r=_C.get(k)
    if r is None:
        stop,dicts,bases,nbytes,size,stopset,dmaps=parse(shared)
        r=[]
        bq=np.frombuffer(q,np.uint8)
        for n,dm,base in zip(DL,dmaps,bases):
            for h in hgrams(bq,n).tolist():
                j=dm.get(h)
                if j is not None: r.append(base+j)
        for a in range(len(q)-3):
            c=int.from_bytes(q[a:a+4],'little')
            if c in stopset: continue
            r.append(nbytes*8+(((c*C1)&M64)>>32)%size)
        r=tuple(dict.fromkeys(r)); _C[k]=r
    return r
def may_contain(s,q,shared):
    for p in qkeys(q,shared):
        if not (s[p>>3]>>(p&7))&1: return False
    return True
