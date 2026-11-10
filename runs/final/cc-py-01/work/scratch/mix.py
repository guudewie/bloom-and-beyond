import sys,pickle; sys.path.insert(0,'scratch')
from common import *
import v4 as M
sh=open('scratch/sh7.bin','rb').read(); S=M.get_shared(sh)
L=S.levels[0]
X=[]
for i in range(0,9423,5):
    buf=np.frombuffer(part(i),np.uint8); hu=np.unique(M.hgrams(buf,4)); X.append(M.present_in(L['hsorted'],L['order'],hu))
X=np.array(X,dtype=np.float32); n=len(X); tr=X[::2]; te=X[1::2]
def cl(Xs,P):  # code length per row for each cluster
    lp=np.log2(np.clip(P,1e-3,1-1e-3)); lq=np.log2(np.clip(1-P,1e-3,1-1e-3))
    return -(Xs@lp.T+(1-Xs)@lq.T)
for K in [1,2,4,8,16,32]:
    rng=np.random.default_rng(0); P=tr[rng.choice(len(tr),K,replace=False)]*0.8+0.1
    for it in range(15):
        a=cl(tr,P).argmin(1)
        P=np.array([(tr[a==k].sum(0)+1)/( (a==k).sum()+2) for k in range(K)])
    print(K,'train bits',cl(tr,P).min(1).mean().round(),'test bits',(cl(te,P).min(1).mean()+np.log2(K)).round())
