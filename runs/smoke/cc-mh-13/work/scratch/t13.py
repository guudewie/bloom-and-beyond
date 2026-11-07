import math,os
import numpy as np
BUDGET_BYTES=6250; PARTITIONS=6926; STEP=10
THR5=float(os.environ.get('THR5','0.9')); RATE=float(os.environ.get('RATE','0.3')); MODE=os.environ.get('MODE','both')
M64=(1<<64)-1; C1=0x9E3779B97F4A7C15; C2=0xC2B2AE3D27D4EB4F
def grams(data,n):
    b=np.frombuffer(data,dtype=np.uint8);w=max(len(b)-n+1,0)
    c=np.zeros(w,np.uint64)
    for j in range(n): c|=b[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def hnp(c):
    x=c*np.uint64(C1); x^=x>>np.uint64(29); x=x*np.uint64(C2); x^=x>>np.uint64(32); return x
def inset(c,arr):
    if len(arr)==0: return np.zeros(len(c),bool)
    at=np.minimum(np.searchsorted(arr,c),len(arr)-1); return arr[at]==c
def okf(sa,sb): return (sa&sb) if MODE=='both' else (sa|sb)
def sel5(data,stop4):
    c5=grams(data,5)
    a=c5&np.uint64(0xFFFFFFFF); b=c5>>np.uint64(8)
    ok=okf(inset(a,stop4),inset(b,stop4))
    h=hnp((c5+np.uint64(5)))
    ok&=((h>>np.uint64(40))&np.uint64(0xFFFFF))<np.uint64(int(RATE*0x100000))
    return h[ok]
R8=float(os.environ.get('R8','0.3'))
def sel8(data,stop4):
    c=grams(data,8); w=len(c)
    if w==0: return np.zeros(0,np.uint64)
    g=inset(grams(data,4),stop4)
    ok=g[:w]&g[4:4+w]
    h=hnp(c+np.uint64(8))
    ok&=((h>>np.uint64(40))&np.uint64(0xFFFFF))<np.uint64(int(R8*0x100000))
    return h[ok]
def train(parts):
    parts=[p for i,p in enumerate(parts) if i%STEP==0]
    s=[np.unique(grams(t,4)) for t in parts]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    stop4=g[c>=math.ceil(0.92*len(s))]
    s5=[np.unique(np.concatenate([sel5(t,stop4),sel8(t,stop4)])) for t in parts]
    g,c=np.unique(np.concatenate(s5),return_counts=True)
    stop5=g[c>=math.ceil(THR5*len(s5))]>>np.uint64(32)
    return np.array([len(stop4)],'<u4').tobytes()+stop4.astype('<u4').tobytes()+np.unique(stop5).astype('<u4').tobytes()
_P={}
def parse(sh):
    if sh not in _P:
        a=int(np.frombuffer(sh[:4],'<u4')[0])
        s4=np.frombuffer(sh[4:4+4*a],'<u4').astype(np.uint64); s5=np.frombuffer(sh[4+4*a:],'<u4').astype(np.uint64)
        _P[sh]=(s4,s5,frozenset(s4.tolist()),frozenset(s5.tolist()))
    return _P[sh]
def size_of(sh): return (BUDGET_BYTES-math.ceil(len(sh)/PARTITIONS))*8
def build(text,sh):
    s4,s5,_,_=parse(sh); size=size_of(sh)
    c=np.unique(grams(text,4)); c=c[~inset(c,s4)]
    bits=np.zeros(size,bool); bits[(((c*np.uint64(C1))>>np.uint64(32))%np.uint64(size)).astype(np.int64)]=True
    h=np.unique(np.concatenate([sel5(text,s4),sel8(text,s4)])); h=h[~inset(h>>np.uint64(32),s5)]
    bits[((h&np.uint64(0xFFFFFFFF))%np.uint64(size)).astype(np.int64)]=True
    return np.packbits(bits,bitorder='little').tobytes()
def may_contain(summary,query,sh):
    s4,s5,ss4,ss5=parse(sh); size=size_of(sh)
    for i in range(len(query)-3):
        c=int.from_bytes(query[i:i+4],'little')
        if c in ss4: continue
        p=(((c*C1)&M64)>>32)%size
        if not (summary[p>>3]>>(p&7))&1: return False
    for i in range(len(query)-4):
        c=int.from_bytes(query[i:i+5],'little')
        a=(c&0xFFFFFFFF) in ss4; b=(c>>8) in ss4
        if not ((a and b) if MODE=='both' else (a or b)): continue
        x=((c+5)*C1)&M64; x^=x>>29; x=(x*C2)&M64; x^=x>>32
        if ((x>>40)&0xFFFFF)>=int(RATE*0x100000): continue
        if (x>>32) in ss5: continue
        p=(x&0xFFFFFFFF)%size
        if not (summary[p>>3]>>(p&7))&1: return False
    for i in range(len(query)-7):
        c=int.from_bytes(query[i:i+8],'little')
        if (c&0xFFFFFFFF) not in ss4 or (c>>32) not in ss4: continue
        x=((c+8)*C1)&M64; x^=x>>29; x=(x*C2)&M64; x^=x>>32
        if ((x>>40)&0xFFFFF)>=int(R8*0x100000): continue
        if (x>>32) in ss5: continue
        p=(x&0xFFFFFFFF)%size
        if not (summary[p>>3]>>(p&7))&1: return False
    return True
