import math, os
import numpy as np
BUDGET=6250; P=6926; STEP=10
CFG=dict((int(a),float(b)) for a,b in (x.split(':') for x in os.environ.get('CFG','4:0.9').split(',')))
NS=sorted(CFG)
K=int(os.environ.get('K','1'))
M64=(1<<64)-1
C1=0x9E3779B97F4A7C15; C2=0xC2B2AE3D27D4EB4F
def codes(buf,n):
    w=max(len(buf)-n+1,0); h=np.zeros(w,dtype=np.uint64)
    for j in range(n): h|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return h | (np.uint64(n)<<np.uint64(56))
def train(parts):
    acc={n:[] for n in NS}; cnt=0
    for i,t in enumerate(parts):
        if i%STEP: continue
        cnt+=1; b=np.frombuffer(t,np.uint8)
        for n in NS: acc[n].append(np.unique(codes(b,n)))
    out=[]
    for n in NS:
        g,c=np.unique(np.concatenate(acc[n]),return_counts=True)
        out.append(g[c>=math.ceil(CFG[n]*cnt)])
    return np.concatenate(out).astype('<u8').tobytes()
def build(text,shared):
    size=(BUDGET-math.ceil(len(shared)/P))*8
    b=np.frombuffer(text,np.uint8)
    cs=np.unique(np.concatenate([codes(b,n) for n in NS]))
    stop=np.frombuffer(shared,'<u8')
    cs=cs[~np.isin(cs,stop)]
    bits=np.zeros(size,bool)
    h=cs*np.uint64(C1)
    for k in range(K):
        bits[((h>>np.uint64(20))%np.uint64(size)).astype(np.int64)]=True
        h=h*np.uint64(C2)+np.uint64(1)
    return np.packbits(bits,bitorder='little').tobytes()
_C={}
def qkeys(q,shared):
    k=(q,shared)
    r=_C.get(k)
    if r is None:
        if shared not in _C: _C[shared]=frozenset(np.frombuffer(shared,'<u8').tolist())
        stop=_C[shared]; size=(BUDGET-math.ceil(len(shared)/P))*8
        r=[]
        for n in NS:
            for a in range(len(q)-n+1):
                c=int.from_bytes(q[a:a+n],'little')|(n<<56)
                if c in stop: continue
                h=(c*C1)&M64
                for _ in range(K):
                    r.append((h>>20)%size); h=(h*C2+1)&M64
        r=tuple(set(r)); _C[k]=r
    return r
def may_contain(s,q,shared):
    for p in qkeys(q,shared):
        if not (s[p>>3]>>(p&7))&1: return False
    return True
