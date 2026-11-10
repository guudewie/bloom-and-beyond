import sys; sys.path.insert(0,'scratch')
import numpy as np, time, pickle, random
from common import *
from genq_lib import lhash,bhash
rng=random.Random(2); nrng=np.random.default_rng(2)
cands={6:set(),10:set(),16:set()}
for L in cands:
    for it in range(3000):
        i=rng.randrange(NP); a=parr(i); b=a.tobytes()
        h=lhash(a,L); _,idx=np.unique(h,return_index=True)
        for p in nrng.choice(idx,size=min(15,len(idx)),replace=False):
            q=b[p:p+L]
            if b'\0' in q: continue
            try: q.decode('utf-8')
            except: continue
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
    res[L]=(cs,df)
    print(L,time.time()-t,flush=True)
pickle.dump(res,open('scratch/cands2.pkl','wb'))
for L,(cs,df) in res.items():
    f=df/NP
    out=[]
    for g,gm in [('rare',(df>0)&(f<=0.01)),('med',(f>0.01)&(f<=0.2)),('com',f>0.2)]:
        out.append(f'{g}:{gm.sum()} pp={1-f[gm].mean():.3f}')
    print(L,' '.join(out))
