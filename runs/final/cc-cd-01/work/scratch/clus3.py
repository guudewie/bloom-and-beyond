import sys, pickle; sys.path.insert(0,'scratch')
from common import *
import v3 as m
sh=pickle.load(open('scratch/sh_v3.pkl','rb')); S=m.get_shared(sh)
idx,X=pickle.load(open('scratch/X.pkl','rb'))
c0=S.counts[0]; B=X[:,:c0].astype(np.float64)
ntr=700
tr=B[:ntr]
g=np.clip(tr.mean(0),0.01,0.99)
def cost(p,x):
    return -(x@np.log2(p).T + (1-x)@np.log2(1-p).T)
H=lambda p: -(p*np.log2(p)+(1-p)*np.log2(1-p))
# bloom grams per partition (4-grams not dict, not stop)
U=[]
for i in idx:
    k=np.unique(m.keys_of(part(i),4))
    gi=S.lookup(0,k); k=k[gi<0]
    at=np.minimum(np.searchsorted(S.stop,k),len(S.stop)-1); k=k[S.stop[at]!=k]
    U.append(k)
print('bloom items mean',np.mean([len(u) for u in U]))
for K in (8,16,32):
    rng=np.random.default_rng(1); asg=rng.integers(0,K,ntr)
    for it in range(15):
        P=np.clip(np.array([(tr[asg==k].sum(0)+2*g)/((asg==k).sum()+2) for k in range(K)]),0.005,0.995)
        asg=cost(P,tr).argmin(1)
    te_asg=cost(P,B[ntr:]).argmin(1)
    for th in (0.5,0.7):
        moved=[];cst=[]
        for k in range(K):
            mem=[U[j] for j in range(ntr) if asg[j]==k]
            if len(mem)<5: continue
            gg,cc=np.unique(np.concatenate(mem),return_counts=True)
            p=(cc+0.5)/(len(mem)+1)
            D=gg[p>=th]; pD=p[p>=th]
            for j in np.flatnonzero(te_asg==k)+ntr:
                moved.append(np.isin(U[j],D).sum())
                cst.append(H(pD).sum())   # approx cost (using train prob)
        print(K,th,'moved items',np.mean(moved),'cost bits',np.mean(cst),flush=True)
