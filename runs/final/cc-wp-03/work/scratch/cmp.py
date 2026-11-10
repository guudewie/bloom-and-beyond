import numpy as np, pickle, sys
class M:
    def __init__(s,path):
        s.LV,s.B,s.K,s.A,s.CONT,s.cell,s.keys=pickle.load(open(path,'rb'))
        s.NB=len(s.B)+1; s.G=len(s.LV)*s.NB; s.NC=~s.CONT
        s.Af=s.A.astype(np.float32); s.ci=s.keys.index((16,'common'))
    def gi(s,n,b): return s.LV.index(n)*s.NB+b
    def score(s,sv,kv,m=5290*8,fix16=True):
        L=s.K@(sv*kv); f=1-np.exp(-L/m)
        c=(1-sv)[None,:]+sv[None,:]*np.power(f[:,None],kv[None,:])
        lc=np.log(np.maximum(c,1e-30))
        E=np.einsum('qpg,pg->qp',s.Af,lc)
        sk=np.where(s.NC,1-np.exp(E),0)
        r=np.array([sk[s.cell==c].sum()/s.NC[s.cell==c].sum() for c in range(len(s.keys))])
        if fix16: r[s.ci]=0.95
        return r.mean(),r
    def cfg(s,spec):
        sv=np.zeros(s.G); kv=np.ones(s.G)
        for (n,b),(a,k) in spec.items(): sv[s.gi(n,b)]=a; kv[s.gi(n,b)]=k
        return sv,kv
M1=M('/tmp/simB.pkl'); M2=M('/tmp/simB2.pkl')
def band_spec(d):  # d: {n: [(s,k) for each of 10 bands]}
    return {(n,b):v for n,l in d.items() for b,v in enumerate(l)}
cur={4:[(1,1)]*9+[(0,1)]}
o4={3:[(1,1)]+[(0,1)]*9, 4:[(1,2)]+[(1,1)]*6+[(0.125,1),(0,1),(0,1)], 5:[(0,1)]*5+[(0.25,1)]+[(0,1)]*4,
    6:[(0,1)]*6+[(1,1)]+[(0,1)]*3, 8:[(0,1)]*8+[(0.25,1),(0,1)]}
for nm,d in [('cur',cur),('o4',o4)]:
    for M_ in (M1,M2):
        v,r=M_.score(*M_.cfg(band_spec(d))); print(nm,round(v,4),np.round(r,2))
import copy
abl={'no3':lambda d:d.pop(3),'no4k2':lambda d:d[4].__setitem__(0,(1,1)),'no4s':lambda d:d[4].__setitem__(7,(0,1)),
     'no5':lambda d:d.pop(5),'no6':lambda d:d.pop(6),'no8':lambda d:d.pop(8)}
for nm,f in abl.items():
    d=copy.deepcopy(o4); f(d)
    print(nm,[round(M_.score(*M_.cfg(band_spec(d)))[0],4) for M_ in (M1,M2)])
