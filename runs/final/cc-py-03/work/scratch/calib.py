from common import *

import numpy as np
S=300
idx=np.arange(0,9423,9423//S)[:S]
for n in (6,10,16):
    hs=[hgrams(np.frombuffer(part(i),np.uint8),n) for i in idx]
    us=[np.unique(h) for h in hs]
    g,c=np.unique(np.concatenate(us),return_counts=True)
    p=c/S
    for lo,hi in ((0.2,1.01),(0.01,0.2),(0,0.01)):
        m=(p>lo)&(p<=hi)
        dist=p[m].mean()
        # position weighted
        allh=np.concatenate(hs[:50])
        pp=p[np.searchsorted(g,allh)]
        mm_=(pp>lo)&(pp<=hi)
        print(n,lo,hi,'distinct-mean',round(dist,3),'pos-mean',round(pp[mm_].mean(),3), 'frac pos',mm_.mean())
