import sys; sys.path.insert(0,'scratch')
import numpy as np,time
from common import *
from gramlib import h32
for n in map(int,sys.argv[1:]):
    t=time.time()
    cnt=np.zeros(1<<32,np.uint16)
    for i in range(NP):
        u=np.unique(h32(parr(i),n)); cnt[u]+=1
    idx=np.nonzero(cnt>=10)[0].astype(np.uint32)
    np.savez(f'scratch/df{n}.npz',h=idx,c=cnt[idx])
    print(n,time.time()-t,len(idx),[(cnt>=k).sum() for k in (94,942,1884,4711,9329)],flush=True)
    del cnt
