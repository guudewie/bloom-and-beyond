import numpy as np, pickle, sys
sys.path.insert(0,'scratch/v'); from v1 import hashes
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
Q=pickle.load(open('scratch/queries.pkl','rb')); EV=Q['EV']
NS=[4,5,6,8,10,12,16]
H=np.zeros((len(EV),len(NS),348),np.int32)
for k,n in enumerate(NS):
    z=np.load(f'scratch/st{n}.npz'); g=z['g']; c=z['c']
    for pi,i in enumerate(EV):
        h=np.unique(hashes(np.asarray(d[offs[i]:offs[i+1]]),n))
        at=np.minimum(np.searchsorted(g,h),len(g)-1); cc=np.where(g[at]==h,c[at],0)
        H[pi,k]=np.bincount(cc,minlength=348)
    print(n,flush=True)
np.save('scratch/hist.npy',H)
