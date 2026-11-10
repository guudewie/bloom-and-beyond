import sys,os; sys.path.insert(0,'scratch')
import numpy as np, pickle
from common import *
from gramlib import codes
Q,EVAL,truth=pickle.load(open(os.environ.get('QF','scratch/qB.pkl'),'rb'))
ns=[3,4,5,6,8]
ans={n:np.ones(truth.shape,bool) for n in ns}
qc={n:[codes(np.frombuffer(q[2],np.uint8),n).tolist() for q in Q] for n in ns}
for j,p in enumerate(EVAL[::3]):
    a=parr(p)
    for n in ns:
        s=set(np.unique(codes(a,n)).tolist())
        for k in range(len(Q)):
            c=qc[n][k]
            if c: ans[n][k,j*3]=all(x in s for x in c)
cells={}
sub=np.arange(0,len(EVAL),3)
for k,q in enumerate(Q): cells.setdefault((q[0],q[1]),[]).append(k)
for n in ns:
    sc={c:(~ans[n][ks][:,sub]).sum()/(~truth[ks][:,sub]).sum() for c,ks in cells.items()}
    print(n, f'{np.mean(list(sc.values())):.4f}', ' '.join(f'{c[0]}/{c[1][:3]}={v:.3f}' for c,v in sorted(sc.items())))
