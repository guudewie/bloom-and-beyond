import numpy as np, sys
sys.path.insert(0,'scratch/v'); from v1 import hashes
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
STEP=20; idx=range(0,6926,STEP)
for n in [int(x) for x in sys.argv[1:]]:
    acc=[]; occ=[]
    for i in idx:
        u,c=np.unique(hashes(np.asarray(d[offs[i]:offs[i+1]]),n),return_counts=True); acc.append(u); occ.append(c)
    g=np.concatenate(acc); oc=np.concatenate(occ); o=np.argsort(g,kind='stable'); g=g[o]; oc=oc[o]
    st=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]])
    cnt=np.diff(np.r_[st,len(g)]).astype(np.int32); occ=np.add.reduceat(oc,st).astype(np.int64)
    np.savez(f'scratch/st{n}.npz',g=g[st],c=cnt,o=occ,L=len(idx)); print(n,len(st),flush=True)
