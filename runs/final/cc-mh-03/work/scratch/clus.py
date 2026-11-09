import numpy as np, pickle
from common import hcodes
ev=pickle.load(open('ev.pkl','rb')); N=len(ev)
n=6
sets=[np.unique(hcodes(t,n)) for t in ev]
g,c=np.unique(np.concatenate(sets),return_counts=True)
df=c/N; sel=g[(df>=0.1)&(df<0.99)]
X=np.stack([np.isin(sel,s) for s in sets]).astype(np.float32)  # N x D
p=X.mean(0)
def H(p):
    p=np.clip(p,1e-6,1-1e-6); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
print('D',len(sel),'marginal H',H(p).sum())
rng=np.random.default_rng(0)
for K in (2,4,8,16,32):
    C=X[rng.choice(N,K,replace=False)]
    for it in range(15):
        # assign by log-likelihood under bernoulli centroids
        P=np.clip(C,0.02,0.98)
        ll=X@np.log(P).T+(1-X)@np.log(1-P).T
        a=ll.argmax(1)
        C=np.stack([X[a==k].mean(0) if (a==k).any() else C[k] for k in range(K)])
    # in-sample conditional entropy (optimistic) with smoothing
    tot=0
    for k in range(K):
        m=a==k; nk=m.sum()
        if nk==0: continue
        pk=(X[m].sum(0)+0.5)/(nk+1)
        tot+=nk*H(pk).sum()
    print(K,'cond H per part',tot/N, 'sizes',np.bincount(a,minlength=K))
