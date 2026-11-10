# for each query and each eval partition lacking it: does exact family F_n prove absence?
from common import *
import numpy as np, pickle, sys
from mkq import E
qs=pickle.load(open('qraw.pkl','rb'))
NE=len(E)
def cell(n,d):
    f=d/NE
    g='absent' if d==0 else 'rare' if f<=0.01 else 'medium' if f<=0.2 else 'common'
    return f'{n}/{g}'
cells={}
for i,(n,q,d) in enumerate(qs): cells.setdefault(cell(n,d),[]).append(i)
print({k:len(v) for k,v in sorted(cells.items())})
NS=(3,4,5,6,8)
sub=int(sys.argv[1]) if len(sys.argv)>1 else 200
P=E[:sub]
# query grams
qg={n:[(np.frombuffer(q,np.uint8)) for (_,q,_) in qs] for n in NS}
qcodes={n:[np.unique(grams(b,n)) if len(b)>=n else np.zeros(0,np.uint64) for b in qg[n]] for n in NS}
pot=np.zeros(len(qs)); proved={n:np.zeros(len(qs)) for n in NS}
for pi in P:
    t=part(pi); b=np.frombuffer(t,np.uint8)
    U={n:np.unique(grams(b,n)) for n in NS}
    for i,(n_,q,d) in enumerate(qs):
        if q in t: continue
        pot[i]+=1
        for n in NS:
            c=qcodes[n][i]
            if len(c)==0: continue
            j=np.searchsorted(U[n],c); j[j>=len(U[n])]=0
            if not np.all(U[n][j]==c): proved[n][i]+=1
for k,v in sorted(cells.items()):
    v=np.array(v)
    print(k, ' '.join(f'F{n}:{proved[n][v].sum()/max(pot[v].sum(),1):.3f}' for n in NS))
