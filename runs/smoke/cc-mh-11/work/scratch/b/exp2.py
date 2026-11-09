import os,math,struct
import numpy as np
BUDGET=6250;PARTS=6926
STEP=10;N=4
HI=float(os.environ.get('HI','0.9'));DLO=float(os.environ.get('DLO','0.02'));DHI=float(os.environ.get('DHI','0.9'))
D=int(os.environ.get('D','20000'))
def codes_of(data,n=N):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def train(parts):
    sampled=[np.unique(codes_of(t)) for i,t in enumerate(parts) if i%STEP==0]
    S=len(sampled)
    g,c=np.unique(np.concatenate(sampled),return_counts=True);df=c/S
    stop=g[df>=HI]
    ok=(df>=DLO)&(df<DHI)
    gg=g[ok];sc=-np.abs(df[ok]-0.5)
    dic=np.sort(gg[np.argsort(-sc,kind='stable')[:D]])
    return struct.pack('<II',len(stop),len(dic))+stop.astype('<u8').tobytes()+dic.astype('<u8').tobytes()
def parse(sh):
    a,b=struct.unpack_from('<II',sh)
    return np.frombuffer(sh,'<u8',a,8),np.frombuffer(sh,'<u8',b,8+8*a)
def build(text,sh):
    size=(BUDGET-math.ceil(len(sh)/PARTS))*8
    stop,dic=parse(sh)
    codes=np.unique(codes_of(text))
    bits=np.zeros(size,dtype=bool)
    nd=len(dic)
    at=np.minimum(np.searchsorted(codes,dic),len(codes)-1)
    bits[:nd]=codes[at]==dic
    for arr in (stop,dic):
        at=np.minimum(np.searchsorted(arr,codes),len(arr)-1);codes=codes[arr[at]!=codes]
    hs=size-nd
    pos=((codes*np.uint64(0x9E3779B97F4A7C15))>>np.uint64(32))%np.uint64(hs)
    bits[nd+pos.astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_C={}
def may_contain(summary,query,sh):
    if sh not in _C:
        stop,dic=parse(sh)
        _C[sh]=(frozenset(stop.tolist()),{x:i for i,x in enumerate(dic.tolist())},{},(BUDGET-math.ceil(len(sh)/PARTS))*8-len(dic))
    stop,dic,qc,hs=_C[sh]
    req=qc.get(query)
    if req is None:
        req=[]
        for i in range(len(query)-N+1):
            c=int.from_bytes(query[i:i+N],'little')
            if c in stop: continue
            j=dic.get(c)
            if j is None: j=len(dic)+((((c*0x9E3779B97F4A7C15)%(1<<64))>>32)%hs)
            req.append(j)
        qc[query]=req
    for j in req:
        if not (summary[j>>3]>>(j&7))&1: return False
    return True
