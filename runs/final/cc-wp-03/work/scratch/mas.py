import numpy as np, pickle, random
from common import *
S,out,truth=pickle.load(open('queries.pkl','rb'))
rng=random.Random(0)
idx=rng.sample(range(len(S)),60)
texts=[part(S[i]) for i in idx]
for key in sorted(out):
    qs=out[key]; tr=truth[key][:,idx]
    hist={}
    for qi,q in enumerate(qs):
        for j,t in enumerate(texts):
            if tr[qi,j]: continue
            L=len(q)
            for n in range(1,L+1):
                if any(q[a:a+n] not in t for a in range(L-n+1)): break
            hist[n]=hist.get(n,0)+1
    tot=sum(hist.values())
    print(key, ' '.join('%d:%.2f'%(n,hist[n]/tot) for n in sorted(hist)))
