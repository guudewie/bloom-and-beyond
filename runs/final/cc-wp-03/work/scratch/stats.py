import numpy as np,time
from common import *
S=list(range(0,6926,10))
for n in [3,4,5,6,8,10,16]:
    t=time.time()
    us=[np.unique(grams(parr(i),n)) for i in S]
    d=np.mean([len(u) for u in us])
    g,c=np.unique(np.concatenate(us),return_counts=True)
    fr=c/len(S)
    print(n,'distinct/part %.0f'%d,'total',len(g),'df>1%%:%d df>5%%:%d df>20%%:%d df>50%%:%d df>90%%:%d'%tuple((fr>x).sum() for x in [.01,.05,.2,.5,.9]),
      'occ-weight share of per-part distinct with df>20%%: %.2f'%((c[fr>.2]).sum()/c.sum()),'%.1fs'%(time.time()-t),flush=True)
