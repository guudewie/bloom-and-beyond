import sys, pickle; sys.path.insert(0,'scratch')
from common import *
Q=pickle.load(open('scratch/queries1.pkl','rb'))
U=list(range(0,9423,9))[::3]; Ui=list(range(0,1047,3))
truth=np.array([q[3][Ui] for q in Q])
cells=sorted(set((q[0],q[1]) for q in Q))
def score(pred):  # pred: may_contain matrix
    assert not (truth & ~pred).any()
    res={}
    for c in cells:
        idx=[i for i,q in enumerate(Q) if (q[0],q[1])==c]
        t=truth[idx]; p=pred[idx]
        res[c]=(~p).sum()/(~t).sum()
    return res
for n in [3,4,5,6]:
    qg=[grams(q[2],n) for q in Q]; allg=np.concatenate(qg); bounds=np.cumsum([0]+[len(g) for g in qg])[:-1]
    pred=np.zeros(truth.shape,bool)
    for j,i in enumerate(U):
        s=np.unique(grams(part(i),n))
        k=np.minimum(np.searchsorted(s,allg),len(s)-1); pres=s[k]==allg
        pred[:,j]=np.logical_and.reduceat(pres,bounds)
    r=score(pred); print(n, ' '.join(f'{c[0]}{c[1][:3]}:{v:.3f}' for c,v in r.items()), 'mean',np.mean(list(r.values())))
