import sys,pickle; sys.path.insert(0,'scratch')
from common import *
g4=np.load('scratch/df4_g.npy'); c4=np.load('scratch/df4_c.npy')
def df(q):
    c=grams(q,4); k=np.minimum(np.searchsorted(g4,c),len(g4)-1); return np.where(g4[k]==c,c4[k],0)/942
Q=pickle.load(open('scratch/queries1.pkl','rb'))
for cell in [(6,'absent'),(6,'medium')]:
    qs=[q for q in Q if (q[0],q[1])==cell]
    ex=0
    for q in qs[:40]:
        d=df(q[2]); print(cell[1], repr(q[2].decode()), np.round(d,3), round(q[3].mean(),3))
