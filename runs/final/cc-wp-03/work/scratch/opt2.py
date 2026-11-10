import numpy as np, pickle, sys
LV,B,K,A,CONT,cell,keys=pickle.load(open(sys.argv[1] if len(sys.argv)>1 else '/tmp/simB.pkl','rb'))
NB=len(B)+1; G=len(LV)*NB
Af=A.astype(np.float32).reshape(-1,G); NC=~CONT
def score(s,k,m=6150*8,detail=False):
    L=K@(s*k); f=1-np.exp(-L/m)
    c=(1-s)[None,:]+s[None,:]*np.power(f[:,None],k[None,:])   # part x G
    lc=np.log(np.maximum(c,1e-30))
    nq=A.shape[0]
    E=(Af.reshape(nq,-1,G)*lc[None,:,:]).sum(2)
    sk=np.where(NC,1-np.exp(E),0)
    res=np.array([sk[cell==c].sum()/NC[cell==c].sum() for c in range(len(keys))])
    return (res.mean(),res) if detail else res.mean()
def gi(n,b): return LV.index(n)*NB+b
s=np.zeros(G); k=np.ones(G)
for b in range(NB-1): s[gi(4,b)]=1
print('baseline model',score(s,k,6238*8))
best=score(s,k)
SV=[0,0.125,0.25,0.5,0.75,1]; KV=[1,2,3]
for it in range(8):
    improved=False
    for g in np.random.RandomState(it).permutation(G):
        for sv in SV:
            for kv in (KV if sv>0 else [1]):
                if sv==s[g] and kv==k[g]: continue
                t=s.copy(); tk=k.copy(); t[g]=sv; tk[g]=kv; v=score(t,tk)
                if v>best+1e-5: best=v; s=t; k=tk; improved=True
    print(it,round(best,4),flush=True)
    if not improved: break
v,r=score(s,k,detail=True); print(np.round(r,2), dict(zip(keys,np.round(r,2))))
for li,n in enumerate(LV): print(n, 's',s[li*NB:(li+1)*NB],'k',k[li*NB:(li+1)*NB], 'load', np.round((K[:,li*NB:(li+1)*NB]*(s*k)[li*NB:(li+1)*NB]).mean(0)))
print('total load', (K@(s*k)).mean())
pickle.dump((s,k),open('/tmp/optsk.pkl','wb'))
