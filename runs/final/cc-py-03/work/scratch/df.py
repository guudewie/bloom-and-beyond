from common import *
import numpy as np, sys
n=int(sys.argv[1]); S=int(sys.argv[2])
idx=np.arange(0,9423,9423//S)[:S]
us=[np.unique(grams(np.frombuffer(part(i),np.uint8),n)) for i in idx]
g,c=np.unique(np.concatenate(us),return_counts=True)
N=len(idx)
p=c/N
print('distinct',len(g))
# entropy cost per partition for exact set assuming independent with known p
# rare grams (c==1): cost ~ log2(1/p) each
H=-(p*np.log2(p)+(1-p)*np.log2(np.maximum(1-p,1e-300)))
H[p>=1]=0
print('total entropy per partition bits', H.sum())
for lo,hi in [(0,0.011),(0.011,0.05),(0.05,0.2),(0.2,0.5),(0.5,0.9),(0.9,0.99),(0.99,1.01)]:
    m=(p>lo)&(p<=hi) if lo>0 else (p<=hi)
    print(lo,hi,'ngrams',m.sum(),'avg present/part',c[m].sum()/N,'Hbits',H[m].sum())
np.save(f'df{n}_{S}.npy',np.stack([g,c.astype(np.uint64)]))
