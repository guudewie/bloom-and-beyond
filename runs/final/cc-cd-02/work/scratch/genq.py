import sys; sys.path.insert(0,'scratch')
import numpy as np, time, pickle, random
from common import *
P=np.uint64(0x100000001B3)
def lhash(arr,L):
    n=len(arr)-L+1
    if n<=0: return np.zeros(0,np.uint64)
    h=np.zeros(n,np.uint64)
    a=arr.astype(np.uint64)
    with np.errstate(over='ignore'):
        for j in range(L):
            h=h*P+a[j:j+n]+np.uint64(1)
    return h
def bhash(q):
    h=0
    for c in q: h=(h*0x100000001B3+c+1)&((1<<64)-1)
    return h
rng=random.Random(1)
cands={6:set(),10:set(),16:set()}
for L in cands:
    for _ in range(60000):
        i=rng.randrange(NP); b=part(i)
        p=rng.randrange(len(b)-L)
        while p>0 and (b[p]&0xC0)==0x80: p-=1
        q=b[p:p+L]
        if len(q)<L or b'\0' in q: continue
        try: q.decode('utf-8')
        except: continue
        cands[L].add(q)
    # absent candidates: splices
    for _ in range(20000):
        i=rng.randrange(NP); b=part(i); j=rng.randrange(NP); c=part(j)
        k=rng.randrange(1,L)
        p=rng.randrange(len(b)-L); r=rng.randrange(len(c)-L)
        q=b[p:p+k]+c[r:r+L-k]
        try: q.decode('utf-8')
        except: continue
        if b'\0' in q: continue
        cands[L].add(q)
res={}
t=time.time()
for L,cs in cands.items():
    cs=sorted(cs); hs=np.array([bhash(q) for q in cs],np.uint64)
    order=np.argsort(hs); hs_s=hs[order]
    df=np.zeros(len(cs),np.int32)
    for i in range(NP):
        h=np.unique(lhash(parr(i),L))
        pos=np.searchsorted(hs_s,h); pos[pos>=len(hs_s)]=0
        m=hs_s[pos]==h
        df[order[pos[m]]]+=1
        if i%2000==0: print(L,i,time.time()-t,flush=True)
    res[L]=(cs,df)
pickle.dump(res,open('scratch/cands.pkl','wb'))
for L,(cs,df) in res.items():
    f=df/NP
    print(L,len(cs),'absent',(df==0).sum(),'rare',((df>0)&(f<=0.01)).sum(),'med',((f>0.01)&(f<=0.2)).sum(),'common',(f>0.2).sum())
