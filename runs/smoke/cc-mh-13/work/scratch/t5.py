import math,os
import numpy as np
BUDGET_BYTES=6250; PARTITIONS=6926; STEP=10
LX=eval(os.environ.get('LX','[5,6]')); TS=float(os.environ.get('TS','0.92')); THRX=float(os.environ.get('THRX','0.9'))
M64=(1<<64)-1; C1=0x9E3779B97F4A7C15; C2=0xC2B2AE3D27D4EB4F
def grams(data,n):
    b=np.frombuffer(data,dtype=np.uint8);w=max(len(b)-n+1,0)
    c=np.zeros(w,np.uint64)
    for j in range(n): c|=b[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def hnp(c,n):
    x=(c+np.uint64(n))*np.uint64(C1); x^=x>>np.uint64(29); x=x*np.uint64(C2); x^=x>>np.uint64(32); return x
def inset(c,arr):
    if len(arr)==0: return np.zeros(len(c),bool)
    at=np.minimum(np.searchsorted(arr,c),len(arr)-1); return arr[at]==c
def selx(data,stop4,n):
    c=grams(data,n); w=len(c)
    ok=np.ones(w,bool)
    if w==0: return np.zeros(0,np.uint64)
    b=np.frombuffer(data,dtype=np.uint8)
    g4=inset(grams(data,4),stop4)
    for j in range(n-3): ok&=g4[j:j+w]
    return hnp(c[ok],n)
def train(parts):
    parts=[p for i,p in enumerate(parts) if i%STEP==0]
    s=[np.unique(grams(t,4)) for t in parts]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    stop4=g[c>=math.ceil(float(os.environ.get('EX','0.92'))*len(s))]; sel4=g[c>=math.ceil(TS*len(s))]
    s5=[np.unique(np.concatenate([selx(t,sel4,n) for n in LX])) for t in parts]
    g,c=np.unique(np.concatenate(s5),return_counts=True)
    stop5=np.unique(g[c>=math.ceil(THRX*len(s5))]>>np.uint64(32))
    return np.array([len(stop4),len(sel4)],'<u4').tobytes()+stop4.astype('<u4').tobytes()+sel4.astype('<u4').tobytes()+stop5.astype('<u4').tobytes()
_P={}
def parse(sh):
    if sh not in _P:
        a,b=[int(x) for x in np.frombuffer(sh[:8],'<u4')]
        s4=np.frombuffer(sh[8:8+4*a],'<u4').astype(np.uint64); v4=np.frombuffer(sh[8+4*a:8+4*a+4*b],'<u4').astype(np.uint64); s5=np.frombuffer(sh[8+4*a+4*b:],'<u4').astype(np.uint64)
        _P[sh]=(s4,s5,frozenset(s4.tolist()),frozenset(s5.tolist()),v4,frozenset(v4.tolist()))
    return _P[sh]
def size_of(sh): return (BUDGET_BYTES-math.ceil(len(sh)/PARTITIONS))*8
def build(text,sh):
    s4,s5,_,_,v4,_=parse(sh); size=size_of(sh)
    c=np.unique(grams(text,4)); c=c[~inset(c,s4)]
    bits=np.zeros(size,bool); bits[(((c*np.uint64(C1))>>np.uint64(32))%np.uint64(size)).astype(np.int64)]=True
    h=np.unique(np.concatenate([selx(text,v4,n) for n in LX])); h=h[~inset(h>>np.uint64(32),s5)]
    bits[((h&np.uint64(0xFFFFFFFF))%np.uint64(size)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_Q={}
def plan(query,sh):
    k=(query,sh)
    if k in _Q: return _Q[k]
    s4,s5,ss4,ss5,v4,sv4=parse(sh); size=size_of(sh); out=[]
    q4=[int.from_bytes(query[i:i+4],'little') in sv4 for i in range(len(query)-3)]
    for i in range(len(query)-3):
        if int.from_bytes(query[i:i+4],'little') not in ss4: out.append((((int.from_bytes(query[i:i+4],'little')*C1)&M64)>>32)%size)
    for n in LX:
        for i in range(len(query)-n+1):
            if not all(q4[i:i+n-3]): continue
            c=int.from_bytes(query[i:i+n],'little')
            x=((c+n)*C1)&M64; x^=x>>29; x=(x*C2)&M64; x^=x>>32
            if (x>>32) in ss5: continue
            out.append((x&0xFFFFFFFF)%size)
    _Q[k]=out
    return out
def may_contain(summary,query,sh):
    for p in plan(query,sh):
        if not (summary[p>>3]>>(p&7))&1: return False
    return True
