import sys; sys.path.insert(0,'scratch')
from common import *
ids=list(range(1,NP,3)); C=len(ids)
for n in (8,12):
    u=np.concatenate([np.unique(grams(parr(i),n)) for i in ids])
    g,c=np.unique(u,return_counts=True); del u
    keep=c>=0.05*C
    np.savez(f'/tmp/df{n}.npz',g=g[keep],f=(c[keep]/C).astype(np.float32))
    print(n,keep.sum(),flush=True)
