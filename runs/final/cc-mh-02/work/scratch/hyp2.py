import numpy as np
rng=np.random.default_rng(0)
for n,real in [(6,.35),(10,.473),(16,.588)]:
    z=np.load(f'scratch/st{n}.npz'); c=z['c']/347; o=z['o'].astype(float)
    p=o/o.sum()
    res=[]
    for M in [1000,3000,10000,30000,100000,300000]:
        s=rng.choice(len(c),size=M,p=p)
        u=np.unique(s); cu=c[u]; co=cu[cu>0.2]
        res.append('M=%d: %.3f(%d)'%(M,1-co.mean(),len(co)))
    print(n,real,' '.join(res))
