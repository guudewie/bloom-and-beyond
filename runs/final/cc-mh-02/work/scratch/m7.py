from model import *
loadH()
edges=[0,1,2,4,7,14,35,70,139,208,313,348]
K4=np.array([1,1,1,1,1,1,1,1,0,0,0])
def kfun(n,c):
    b=np.searchsorted(edges,c,side='right')-1
    return K4[b] if n==4 else np.zeros(len(c))
cfg={16:8000,10:4000,6:2000}
def run(cfg,alpha=1.0,v=False):
    D={n:dict_top(n,0.2,0.9,k,alpha) for n,k in cfg.items() if k}
    return evaluate2(D,kfun,verbose=v)
b=run(cfg,v=True); print('base',b)
for n in [6,8,10,12,16]:
    for d in [2000,6000]:
        c2=dict(cfg); c2[n]=c2.get(n,0)+d; print(n,d,'%.4f'%(run(c2)-b))
for a in [0.5,0.75]: print('alpha',a,run(cfg,a)-b)
