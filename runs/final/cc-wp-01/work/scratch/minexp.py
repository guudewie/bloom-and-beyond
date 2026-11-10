# measure distinct minimizer counts per partition under df order, for several w
import sys; sys.path.insert(0,'scratch')
from common import *
N=693
g4=np.load('scratch/df4_g.npy'); p4=np.load('scratch/df4_c.npy')/N
for i in (100,2000,5000):
    c=codes(part(i),4)
    at=np.minimum(np.searchsorted(g4,c),len(g4)-1); df=np.where(g4[at]==c,p4[at],0.0)
    nd=df<0.6
    rank=np.where(nd, df, 9.0)  # dict grams never chosen
    # tie-break by code: combine
    key=rank*1e0
    print(i,'distinct nondict',len(np.unique(c[nd])),end=' ')
    for w in (2,3,5,7,13):
        L=len(c)-w+1
        win=np.stack([key[j:j+L] for j in range(w)]); cw=np.stack([c[j:j+L] for j in range(w)])
        # lexicographic min on (key, code)
        o=np.lexsort((cw, win),axis=0)[0]
        sel=cw[o,np.arange(L)]; ok=win[o,np.arange(L)]<9
        print(f'w{w}:{len(np.unique(sel[ok]))}',end=' ')
    print()
