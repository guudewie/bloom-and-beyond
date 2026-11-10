import sys; sys.path.insert(0,'scratch')
from common import *
S=list(range(3,6926,10))
for n in (3,4,5,6,7,8):
    allc=np.concatenate([np.unique(codes(part(i),n)) for i in S])
    g,c=np.unique(allc,return_counts=True)
    np.save(f'scratch/df{n}_g.npy',g); np.save(f'scratch/df{n}_c.npy',c.astype(np.int32))
    df=c/len(S)
    print(n,len(g),[int((df>=t).sum()) for t in (0.01,0.05,0.2,0.5,0.9)],flush=True)
