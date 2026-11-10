import numpy as np, pickle, sys
exec(open('opt2.py').read().split("def gi(n,b)")[0].replace("def score(s,k,m=6150*8,","def score(s,k,m=5290*8,"))
def gi(n,b): return LV.index(n)*NB+b
ci=keys.index((16,'common'))
_score=score
def score(s,k,m=5290*8,detail=False):
    v,r=_score(s,k,m,True); r=r.copy(); r[ci]=0.95
    return (r.mean(),r) if detail else r.mean()
s=np.zeros(G); k=np.ones(G)
for b in range(NB-1): s[gi(4,b)]=1
print('current model',score(s,k,detail=True))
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
v,r=score(s,k,detail=True); print(dict(zip(keys,np.round(r,2))))
for li,n in enumerate(LV): print(n, 's',s[li*NB:(li+1)*NB],'k',k[li*NB:(li+1)*NB], 'load', np.round((K[:,li*NB:(li+1)*NB]*(s*k)[li*NB:(li+1)*NB]).mean(0)))
