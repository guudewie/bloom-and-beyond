import numpy as np, sys
sys.path.insert(0,'scratch/v'); from v1 import hashes
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
rng=np.random.default_rng(0)
ST={n:np.load(f'scratch/st{n}.npz') for n in [6,10,16]}
def dfs(n,h):
    g=ST[n]['g'];c=ST[n]['c']; at=np.minimum(np.searchsorted(g,h),len(g)-1); return np.where(g[at]==h,c[at],0)/347
idx=rng.choice(6926,300,replace=False)
for name in ['uniform','wordstart','charboundary']:
    out=[]
    for n,real_c,real_m in [(6,.35,.9175),(10,.473,.9406),(16,.588,.948)]:
        D=[]
        for i in idx:
            t=np.asarray(d[offs[i]:offs[i+1]]); h=hashes(t,n)
            if name=='wordstart': ok=np.r_[False, t[:-1]==32][:len(h)]
            elif name=='charboundary': ok=((t[:len(h)]&0xC0)!=0x80)&np.r_[((t[n:]&0xC0)!=0x80),np.ones(1,bool)][:len(h)]
            else: ok=np.ones(len(h),bool)
            D.append(dfs(n,h[ok]))
        D=np.concatenate(D)
        co=D[D>0.2]; me=D[(D>0.01)&(D<=0.2)]
        out.append('%d: co %.3f(real %.3f) me %.3f(real %.3f) shares ra%.2f me%.2f co%.2f'%(n,1-co.mean(),real_c,1-me.mean(),real_m,(D<=0.01).mean(),((D>0.01)&(D<=0.2)).mean(),(D>0.2).mean()))
    print(name); print('\n'.join(out))
