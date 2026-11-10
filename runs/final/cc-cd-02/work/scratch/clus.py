import sys; sys.path.insert(0,'scratch')
import numpy as np, time
from common import *
from gramlib import codes
x4=np.load('scratch/x4.npz'); x6=np.load('scratch/x6.npz')
F4=np.sort(x4['u'][(x4['f']>=0.05)&(x4['f']<0.995)]); F6=np.sort(x6['u'][x6['f']>=0.1])
print(len(F4),len(F6))
idx=np.arange(0,NP,4)
B=np.zeros((len(idx),len(F4)+len(F6)),bool)
for r,i in enumerate(idx):
    a=parr(i)
    for F,n,off in ((F4,4,0),(F6,6,len(F4))):
        c=np.unique(codes(a,n)); at=np.minimum(np.searchsorted(F,c),len(F)-1); ok=F[at]==c
        B[r,off+at[ok]]=True
np.save('scratch/B.npy',B)
def H(p):
    p=np.clip(p,1e-9,1-1e-9); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
p=B.mean(0)
print('marginal bits per partition: 4:',H(p[:len(F4)]).sum(),' 6:',H(p[len(F4):]).sum())
Bf=B.astype(np.float32)
rng=np.random.default_rng(0)
for K in (16,64,256):
    C=Bf[rng.choice(len(Bf),K,replace=False)]
    for it in range(8):
        # assign by min hamming = max (b.c - ...) ; use dot products
        d=(Bf@(1-2*C).T)+C.sum(1)[None,:]  # hamming up to const
        a=d.argmin(1)
        for k in range(K):
            m=a==k
            if m.any(): C[k]=Bf[m].mean(0)
    # cost under cluster model (bernoulli per cluster, smoothed)
    cost=0
    for k in range(K):
        m=a==k
        if m.any():
            pk=(B[m].sum(0)+0.5)/(m.sum()+1)
            cost+=H(pk).sum()*m.sum()+K*0  # ignoring model cost
    print(K,'cluster-conditional bits per partition',cost/len(B), 'sizes',np.bincount(a,minlength=K).max())
