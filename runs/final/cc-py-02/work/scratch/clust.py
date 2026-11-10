import sys; sys.path.insert(0,'scratch')
from common import *
d=np.load('/tmp/df4.npz'); g=d['g'];f=d['f']; s=f>=0.25; g=g[s]
ids=list(range(2,NP,6)); 
X=np.array([np.isin(g,np.unique(grams(parr(i),4))) for i in ids])
print(X.shape,flush=True)
def H(p): p=np.clip(p,1e-4,1-1e-4); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
tr=X[::2]; te=X[1::2]
def cost(te,cent,assign):
    # code te rows with prob from assigned cluster
    P=np.clip(cent[assign],0.01,0.99)
    return -(te*np.log2(P)+(~te)*np.log2(1-P)).sum(1).mean()
p0=tr.mean(0)
print('global',cost(te,p0[None],np.zeros(len(te),int)))
rng=np.random.default_rng(0)
for K in (2,4,8,16,32):
    C=tr[rng.choice(len(tr),K,replace=False)].astype(float)
    for it in range(15):
        P=np.clip(C,0.02,0.98); L=tr@np.log(P).T+(~tr)@np.log(1-P).T
        a=L.argmax(1)
        C=np.array([tr[a==k].mean(0) if (a==k).any() else C[k] for k in range(K)])
    P=np.clip(C,0.02,0.98); L=te@np.log(P).T+(~te)@np.log(1-P).T; at=L.argmax(1)
    print(K,cost(te,C,at)+np.log2(K))
