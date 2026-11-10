import sys; sys.path.insert(0,'scratch')
import numpy as np, pickle, random
from common import *
from genq_lib import lhash,bhash
mode=sys.argv[1]; out=sys.argv[2]; per=int(sys.argv[3]) if len(sys.argv)>3 else 100
r1=pickle.load(open('scratch/cands.pkl','rb')); r2=pickle.load(open('scratch/cands2.pkl','rb'))
flt={'all':lambda q:True,'no4sp':lambda q:b'    ' not in q,'no2sp':lambda q:b'  ' not in q}[mode]
rng=random.Random(7)
Q=[]
for L in (6,10,16):
    d=dict(zip(*r1[L])); d.update(zip(*r2[L]))
    cs=[q for q in sorted(d) if flt(q)]; df=np.array([d[q] for q in cs]); f=df/NP
    groups={'absent':df==0,'rare':(df>0)&(f<=0.01),'medium':(f>0.01)&(f<=0.2),'common':f>0.2}
    for g,m in groups.items():
        idx=list(np.nonzero(m)[0]); rng.shuffle(idx)
        for i in idx[:per]: Q.append((L,g,cs[i],int(df[i])))
EVAL=np.arange(0,NP,10)
truth=np.zeros((len(Q),len(EVAL)),bool)
for L in (6,10,16):
    qi=[k for k,q in enumerate(Q) if q[0]==L]
    hs=np.array([bhash(Q[k][2]) for k in qi],np.uint64)
    for j,p in enumerate(EVAL):
        truth[qi,j]=np.isin(hs,lhash(parr(p),L))
pickle.dump((Q,EVAL,truth),open(out,'wb'))
