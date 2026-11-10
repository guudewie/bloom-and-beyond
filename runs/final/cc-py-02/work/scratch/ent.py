import sys; sys.path.insert(0,'scratch')
from common import *
ids=list(range(0,NP,10)); C=len(ids)
def H(f): 
    f=np.clip(f,1e-12,1-1e-12); return -(f*np.log2(f)+(1-f)*np.log2(1-f))
for n in [4,5]:
    u=np.concatenate([np.unique(grams(parr(i),n)) for i in ids])
    g,c=np.unique(u,return_counts=True); f=c/C
    for lo in (0.002,0.01,0.05,0.2):
        sel=f>=lo
        print(n,lo,'dict',sel.sum(),'sumH',H(f[sel]).sum(),'items not in dict per part',c[~sel].sum()/C,flush=True)
