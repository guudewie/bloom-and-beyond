import sys; sys.path.insert(0,'scratch')
from common import *
ids=list(range(0,NP,20)); C=len(ids)
for n in [4,6,8,10,16]:
    u=np.concatenate([np.unique(grams(parr(i),n)) for i in ids])
    g,c=np.unique(u,return_counts=True)
    f=c/C
    print(n, 'distinct',len(g), ' df>=.2:',(f>=.2).sum(),' >=.05:',(f>=.05).sum(),' >=.01:',(f>=.01).sum(), ' >=.5', (f>=.5).sum(), '>=.9',(f>=.9).sum(),flush=True)
    # per partition: avg number of grams with df>=x
    for x in (.01,.05,.2,.5,.9):
        print('   per-part sum count with df>=',x, (c[f>=x]).sum()/C)
