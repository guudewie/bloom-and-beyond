import numpy as np, pickle, itertools
LV,B,K,A,CONT,cell,keys=pickle.load(open('/tmp/simA.pkl','rb'))
NB=len(B)+1; G=len(LV)*NB
Af=A.astype(np.float32)
NC=~CONT
def score(kg,m=6200*8,detail=False):
    kg=np.asarray(kg,np.float32)
    L=K@kg; f=1-np.exp(-L/m)            # per partition
    E=Af@kg                              # pairs x part
    sk=1-np.power(f[None,:],E)
    sk=np.where(NC,sk,0)
    res=np.array([sk[cell==c].sum()/NC[cell==c].sum() for c in range(len(keys))])
    return (res.mean(),res) if detail else res.mean()
def gi(n,b): return LV.index(n)*NB+b
base=np.zeros(G); 
for b in range(5): base[gi(4,b)]=1
s,r=score(base,6238*8,True); print('baseline model',s,np.round(r,2))
# greedy coordinate search
kg=base.copy(); best=score(kg)
for it in range(6):
    improved=False
    for g in range(G):
        for v in [0,0.5,1,2,3]:
            if v==kg[g]: continue
            t=kg.copy(); t[g]=v; s=score(t)
            if s>best+1e-4: best=s; kg=t; improved=True
    print(it,best,flush=True)
    if not improved: break
s,r=score(kg,detail=True); print(np.round(r,2))
for li,n in enumerate(LV): print(n, kg[li*NB:(li+1)*NB], 'keys/part', np.round(K[:,li*NB:(li+1)*NB].mean(0)))
