from common import *
import numpy as np
S=300
idx=np.arange(0,9423,9423//S)[:S]
rng=np.random.default_rng(0)
for n in (6,10,16):
    hs=[hgrams(np.frombuffer(part(i),np.uint8),n) for i in idx]
    us=[np.unique(h) for h in hs]
    g,c=np.unique(np.concatenate(us),return_counts=True)
    p=c/S
    for k in range(50):
        b=part(idx[k]); h=hs[k]
        pos=rng.integers(0,len(h),4000)
        if k==0: rec=[]
        for q in pos:
            s=b[q:q+n]
            rec.append((p[np.searchsorted(g,h[q])], s.strip()==b'', s.isspace() or s.strip(b' ')==b''))
    pp=np.array([r[0] for r in rec]); ws=np.array([r[2] for r in rec]); 
    m=pp>0.2
    print(n,'all',pp[m].mean(),'non-ws',pp[m&~ws].mean(),'<0.99',pp[m&(pp<0.99)].mean(), 'nonws<.99', pp[m&~ws&(pp<0.99)].mean())
