import sys,pickle; sys.path.insert(0,'scratch')
from common import *
cells,allq,T,nq=pickle.load(open('scratch/truth.pkl','rb'))
EV=list(range(0,6926,7)); N=693
df4g=np.load('scratch/df4_g.npy'); df4p=np.load('scratch/df4_c.npy')/N
pidx=list(range(0,len(EV),9))
sets=[set(np.unique(codes(part(EV[j]),4)).tolist()) for j in pidx]
def dfof(c):
    i=np.searchsorted(df4g,c); return df4p[i] if i<len(df4g) and df4g[i]==c else 0.0
i=0
for k in sorted(cells):
    qs=cells[k]; tt=T[i:i+len(qs)][:,pidx]; i+=len(qs)
    cat=np.zeros(5)
    for qi,q in enumerate(qs):
        cs=[int.from_bytes(q[a:a+4],'little') for a in range(len(q)-3)]
        for pj in range(len(pidx)):
            if tt[qi,pj]: continue
            ab=[dfof(c) for c in cs if c not in sets[pj]]
            if not ab: cat[0]+=1
            else:
                mx=max(ab)
                cat[1 if mx>=0.6 else 2 if mx>=0.2 else 3 if mx>=0.05 else 4]+=1
    cat/=cat.sum()
    print(k, 'allpresent=%.2f maxabsentdf>=.6:%.2f .2-.6:%.2f .05-.2:%.2f <.05:%.2f'%tuple(cat))
