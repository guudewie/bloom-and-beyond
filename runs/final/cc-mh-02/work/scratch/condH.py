import numpy as np, sys
sys.path.insert(0,'scratch/v'); from v1 import hashes
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy'); lens=np.diff(offs)
n=6
z=np.load(f'scratch/st{n}.npz'); c=z['c']/z['L']; g=z['g']
D=g[(c>0.2)&(c<0.9)]; print(len(D))
def pres(i):
    h=np.unique(hashes(np.asarray(d[offs[i]:offs[i+1]]),n)); return np.isin(D,h)
tr=np.arange(0,6926,20); te=np.arange(7,6926,50)
Xtr=np.array([pres(i) for i in tr]); Xte=np.array([pres(i) for i in te])
def H(p): p=np.clip(p,1e-4,1-1e-4); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
def xent(p,x): p=np.clip(p,1e-3,1-1e-3); return -(x*np.log2(p)+(1-x)*np.log2(1-p)).sum(1).mean()
p0=Xtr.mean(0); print('uncond', xent(np.broadcast_to(p0,Xte.shape),Xte))
for nb in [4,8,16]:
    q=np.quantile(lens[tr],np.linspace(0,1,nb+1)[1:-1]); btr=np.searchsorted(q,lens[tr]); bte=np.searchsorted(q,lens[te])
    P=np.array([(Xtr[btr==b].sum(0)+p0)/( (btr==b).sum()+1) for b in range(nb)])
    print(nb,'cond',xent(P[bte],Xte))
print('test parts len',lens[te].mean())
