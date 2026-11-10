import sys; sys.path.insert(0,'scratch')
from common import *
sys.path.insert(0,'scratch'); import v1 as M
M.T=0.2
sh=M.train(part(i) for i in range(0,9423,20))
n,g,p,bins,sorter,_=M.parse_shared(sh)
pp=np.clip(p,1e-3,1-1e-3)
H=-(pp*np.log2(pp)+(1-pp)*np.log2(1-pp))
print('sumH',H.sum())
# per-bin
hb=0
for lo,hi,maj in bins:
    q=p[lo:hi].mean(); hb+=(hi-lo)*(-(q*np.log2(q)+(1-q)*np.log2(1-q)))
print('binH',hb)
# actual conditional: per-partition, logistic on size
gs=g[sorter]; X=[]
for i in range(0,9423,200):
    codes=np.unique(M.codes_of(part(i))); at=np.minimum(np.searchsorted(gs,codes),n-1); ok=gs[at]==codes
    pr=np.zeros(n,bool); pr[sorter[at[ok]]]=True; X.append(pr)
X=np.array(X); print('empirical bits under p',-(np.where(X,np.log2(pp),np.log2(1-pp))).sum(1).mean())
dens=X.mean(1); print('density range',dens.min(),dens.max())
