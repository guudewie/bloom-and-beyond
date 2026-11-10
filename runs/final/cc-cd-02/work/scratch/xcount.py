import sys; sys.path.insert(0,'scratch')
import numpy as np,time
from common import *
from gramlib import codes
LS=[int(x) for x in sys.argv[1:]]
SAMPLE=4
idxs=list(range(0,NP,SAMPLE)); tot=len(idxs)
thr=int(0.01*tot)
acc={n:(np.zeros(0,np.uint64),np.zeros(0,np.int32)) for n in LS}
buf={n:[] for n in LS}
t=time.time()
def flush(done):
    for n in LS:
        u,c=np.unique(np.concatenate(buf[n]),return_counts=True)
        U0,C0=acc[n]
        u=np.concatenate([U0,u]); c=np.concatenate([C0,c.astype(np.int32)])
        o=np.argsort(u,kind='stable'); u=u[o]; c=c[o]
        first=np.r_[True,u[1:]!=u[:-1]]; idx=np.cumsum(first)-1
        c=np.bincount(idx,weights=c).astype(np.int32); u=u[first]
        keep=c+(tot-done)>=thr
        acc[n]=(u[keep],c[keep]); buf[n]=[]
for j,i in enumerate(idxs):
    a=parr(i)
    for n in LS: buf[n].append(np.unique(codes(a,n)))
    if (j+1)%100==0 or j==tot-1:
        flush(j+1); print(j,time.time()-t,[len(acc[n][0]) for n in LS],flush=True)
for n in LS:
    u,c=acc[n]; m=c>=thr
    np.savez(f'scratch/x{n}.npz',u=u[m],f=c[m]/tot)
