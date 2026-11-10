import sys, pickle; sys.path.insert(0,'scratch')
import numpy as np
import v3 as m
sh=pickle.load(open('scratch/sh_v3.pkl','rb')); S=m.get_shared(sh)
idx,X=pickle.load(open('scratch/X.pkl','rb'))
c0=S.counts[0]
B=X[:,:c0].astype(np.float64)
tr,te=B[:500],B[500:]
def cost(p,x):  # bits for each row x under each cluster p  -> (n,K)
    lp=np.log2(p); lq=np.log2(1-p)
    return -(x@lp.T + (1-x)@lq.T)
g=np.clip(tr.mean(0),0.01,0.99)
print('global',cost(g[None],te).mean())
for K in (4,8,16,32,64):
    rng=np.random.default_rng(1)
    asg=rng.integers(0,K,len(tr))
    for it in range(15):
        P=np.array([(tr[asg==k].sum(0)+2*g)/( (asg==k).sum()+2) for k in range(K)])
        P=np.clip(P,0.005,0.995)
        asg=cost(P,tr).argmin(1)
    c=cost(P,te).min(1).mean()
    print(K,'test bits',c, 'train',cost(P,tr).min(1).mean())
