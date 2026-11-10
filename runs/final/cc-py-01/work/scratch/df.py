import sys; sys.path.insert(0,'scratch')
from common import *
for n in [3,4]:
    S=[np.unique(grams(part(i),n)) for i in range(0,9423,10)]
    g,c=np.unique(np.concatenate(S),return_counts=True)
    N=len(S); p=c/N
    np.save(f'scratch/df{n}_g.npy',g); np.save(f'scratch/df{n}_c.npy',c)
    H=-(p*np.log2(p)+(1-p)*np.log2(np.maximum(1-p,1e-12)))
    print(n,'vocab',len(g),'sumH',H.sum(), 'avg per part',c.sum()/N)
    for lo,hi in [(0,0.002),(0.002,0.01),(0.01,0.05),(0.05,0.2),(0.2,0.5),(0.5,0.9),(0.9,1.01)]:
        m=(p>lo)&(p<=hi); print(f'  df({lo},{hi}] grams {m.sum()} present/part {c[m].sum()/N:.0f} H {H[m].sum():.0f}')
