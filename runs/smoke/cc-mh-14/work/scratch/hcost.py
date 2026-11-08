import numpy as np, sys
sys.path.insert(0,'scratch'); from load import load; import v1
P=load(); S=P[::10]; N=len(S)
def H(f): f=np.clip(f,1e-9,1-1e-9); return -(f*np.log2(f)+(1-f)*np.log2(1-f))
for n in [3,4,5,6,7,8,10,12]:
    g,c=np.unique(np.concatenate([np.unique(v1.hashes(b,n)) for b in S]),return_counts=True)
    f=c/N
    print(n, end=' ')
    for t in [0.02,0.05,0.1,0.2,0.3,0.5]:
        s=f>=t; print(f'[t{t}: {s.sum()} grams H={H(f[s]).sum():.0f} present={f[s].sum():.0f}]',end=' ')
    print(flush=True)
