import sys,pickle; sys.path.insert(0,'scratch')
from common import *
import v3 as M
sh=open('scratch/sh04.bin','rb').read(); S=M.get_shared(sh)
X={li:[] for li in range(len(S.levels))}; C={li:[] for li in range(len(S.levels))}; sz=[]
for i in range(0,9423,10):
    buf=np.frombuffer(part(i),np.uint8); prev=None
    sz.append(len(np.unique(M.codes4(buf))))
    for li,L in enumerate(S.levels):
        hu=np.unique(M.hgrams(buf,L['n'])); pr=M.present_in(L['hsorted'],L['order'],hu); cm=M.coded_mask(S,li,prev)
        X[li].append(pr); C[li].append(cm); prev=pr&cm
sz=np.array(sz)
def H(p): p=np.clip(p,1e-4,1-1e-4); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
for K in [1,2,4,8]:
    cls=np.digitize(sz,np.quantile(sz,np.linspace(0,1,K+1)[1:-1]))
    tot=[]
    for li in X:
        x=np.array(X[li]); c=np.array(C[li]); bits=0
        for k in range(K):
            m=cls==k; n=c[m].sum(0); p=(x[m]&c[m]).sum(0)/np.maximum(n,1)
            bits+=(n*H(p)).sum()
        tot.append(bits/len(sz))
    print(K,[round(t) for t in tot],round(sum(tot)))
