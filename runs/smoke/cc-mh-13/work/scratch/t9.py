import math,os
import numpy as np
BUDGET_BYTES=6250; PARTITIONS=6926; STEP=10
M64=(1<<64)-1; C1=0xFF51AFD7ED558CCD; C2=0xC2B2AE3D27D4EB4F
T5=float(os.environ.get('T5','0.9')); T6=float(os.environ.get('T6','0.9'))
def grams(data,n):
    b=np.frombuffer(data,dtype=np.uint8);w=max(len(b)-n+1,0)
    c=np.zeros(w,np.uint64)
    for j in range(n): c|=b[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def hn(c,n):
    x=(c+np.uint64(n))*np.uint64(C1); x^=x>>np.uint64(29); x=x*np.uint64(C2); x^=x>>np.uint64(32); return x
def hp(c,n):
    x=((c+n)*C1)&M64; x^=x>>29; x=(x*C2)&M64; x^=x>>32; return x
def inset(c,arr):
    if len(arr)==0: return np.zeros(len(c),bool)
    at=np.minimum(np.searchsorted(arr,c),len(arr)-1); return arr[at]==c
def k5(data,s4):
    c=grams(data,5); w=len(c)
    if w==0: return c,np.zeros(0,bool)
    g=inset(grams(data,4),s4); ok=g[:w]&g[1:w+1]
    return hn(c,5),ok          # hash of all 5-grams, ok=eligible
def k6(data,s4,s5):
    h,ok=k5(data,s4)           # 5-gram hashes
    if len(h)<2: return np.zeros(0,np.uint64)
    st=ok&inset(h>>np.uint64(32),s5)   # eligible & stopped (common 5-grams)
    w=len(h)-1
    sel=st[:w]&st[1:w+1]
    c6=grams(data,6)
    return hn(c6[sel],6)
def train(parts):
    parts=[p for i,p in enumerate(parts) if i%STEP==0]; n=len(parts)
    s=[np.unique(grams(t,4)) for t in parts]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    s4=g[c>=math.ceil(0.92*n)]
    s5l=[np.unique((lambda r:r[0][r[1]])(k5(t,s4))) for t in parts]
    g,c=np.unique(np.concatenate(s5l),return_counts=True)
    s5=np.unique(g[c>=math.ceil(T5*n)]>>np.uint64(32))
    s6l=[np.unique(k6(t,s4,s5)) for t in parts]
    g,c=np.unique(np.concatenate(s6l),return_counts=True)
    s6=np.unique(g[c>=math.ceil(T6*n)]>>np.uint64(32))
    return np.array([len(s4),len(s5)],'<u4').tobytes()+s4.astype('<u4').tobytes()+s5.astype('<u4').tobytes()+s6.astype('<u4').tobytes()
_P={}
def parse(sh):
    if sh not in _P:
        a,b=[int(x) for x in np.frombuffer(sh[:8],'<u4')]
        s4=np.frombuffer(sh[8:8+4*a],'<u4').astype(np.uint64); s5=np.frombuffer(sh[8+4*a:8+4*a+4*b],'<u4').astype(np.uint64); s6=np.frombuffer(sh[8+4*a+4*b:],'<u4').astype(np.uint64)
        _P[sh]=(s4,s5,s6,frozenset(s4.tolist()),frozenset(s5.tolist()),frozenset(s6.tolist()))
    return _P[sh]
def size_of(sh): return (BUDGET_BYTES-math.ceil(len(sh)/PARTITIONS))*8
def build(text,sh):
    s4,s5,s6,_,_,_=parse(sh); size=size_of(sh)
    c=np.unique(grams(text,4)); c=c[~inset(c,s4)]
    bits=np.zeros(size,bool); bits[(((c*np.uint64(C1))>>np.uint64(32))%np.uint64(size)).astype(np.int64)]=True
    h,ok=k5(text,s4); h=np.unique(h[ok]); h=h[~inset(h>>np.uint64(32),s5)]
    bits[((h&np.uint64(0xFFFFFFFF))%np.uint64(size)).astype(np.int64)]=True
    h=np.unique(k6(text,s4,s5)); h=h[~inset(h>>np.uint64(32),s6)]
    bits[((h&np.uint64(0xFFFFFFFF))%np.uint64(size)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
_Q={}
def plan(query,sh):
    k=(query,sh)
    if k in _Q: return _Q[k]
    s4,s5,s6,f4,f5,f6=parse(sh); size=size_of(sh); out=[]
    L=len(query)
    q4=[int.from_bytes(query[i:i+4],'little') in f4 for i in range(L-3)]
    for i in range(L-3):
        if not q4[i]: out.append((((int.from_bytes(query[i:i+4],'little')*C1)&M64)>>32)%size)
    el5=[];st5=[]
    for i in range(L-4):
        e=q4[i] and q4[i+1]
        x=hp(int.from_bytes(query[i:i+5],'little'),5)
        s=(x>>32) in f5
        el5.append(e); st5.append(e and s)
        if e and not s: out.append((x&0xFFFFFFFF)%size)
    for i in range(L-5):
        if st5[i] and st5[i+1]:
            x=hp(int.from_bytes(query[i:i+6],'little'),6)
            if (x>>32) not in f6: out.append((x&0xFFFFFFFF)%size)
    _Q[k]=out
    return out
def may_contain(summary,query,sh):
    for p in plan(query,sh):
        if not (summary[p>>3]>>(p&7))&1: return False
    return True
