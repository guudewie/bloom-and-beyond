import numpy as np, pickle, sys
from common import codes
ev=pickle.load(open('ev.pkl','rb')); Q,truth=pickle.load(open('queries.pkl','rb'))
N=len(ev)
n=int(sys.argv[1]); W=[int(x) for x in sys.argv[2].split(',')]; DTH=float(sys.argv[3])
C=[codes(t,n) for t in ev]
g,c=np.unique(np.concatenate([np.unique(x) for x in C]),return_counts=True)
def score(x):
    k=np.searchsorted(g,x); k=np.minimum(k,len(g)-1); cnt=np.where(g[k]==x,c[k],0)
    hsh=((x*np.uint64(0x9E3779B97F4A7C15))>>np.uint64(40)).astype(np.int64)
    s=cnt.astype(np.int64)*(1<<24)+hsh
    s[cnt>=DTH*N]=np.iinfo(np.int64).max
    return s
INF=np.iinfo(np.int64).max
def mins(x,w):
    s=score(x)
    if len(x)<w: return np.zeros(0,np.uint64)
    from numpy.lib.stride_tricks import sliding_window_view as sw
    V=sw(s,w); a=V.argmin(1)+np.arange(len(V)); ok=s[a]<INF
    return np.unique(x[a[ok]])
out={}
for w in W:
    sets=[mins(x,w) for x in C]
    nd=np.mean([len(s) for s in sets])
    allnd=np.mean([ (score(np.unique(x))<INF).sum() for x in C])
    A={}
    qm=[(key,i,mins(codes(q,n),w)) for key in Q for i,q in enumerate(Q[key])]
    allq=np.unique(np.concatenate([m for _,_,m in qm]))
    P=np.stack([np.isin(allq,s) for s in sets],1)  # (allq, N)
    for key,i,m in qm:
        idx=np.searchsorted(allq,m)
        A[(key,i)]=(~P[idx]).sum(0)
    out[w]=(nd,A)
    print(n,w,'distinct mins/part',nd,'all nondict',allnd,flush=True)
pickle.dump(out,open(f'min_{n}_{sys.argv[2]}_{DTH}.pkl','wb'))
