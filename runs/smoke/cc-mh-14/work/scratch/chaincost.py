import numpy as np, sys
sys.path.insert(0,'scratch'); from load import load; import v5
P=load(); E=np.load('scratch/E.npy')
TR=[P[i] for i in E[::20]]; TE=[P[i] for i in E[7::130]]
t=float(sys.argv[1]); NS=list(range(4,int(sys.argv[2])+1))
N=len(TR)
H={}  # per text: dict n-> hashes
def hs(b): return v5.all_hashes(b,NS)
trh=[hs(b) for b in TR]; teh=[hs(b) for b in TE]
ent={}; par={}
for n in NS:
    g,c=np.unique(np.concatenate([np.unique(x[n]) for x in trh]),return_counts=True)
    ent[n]=g[c>=t*N]
    if n>NS[0]:
        # parents: find occurrences
        pa=np.zeros(len(ent[n]),np.uint64); sa=np.zeros(len(ent[n]),np.uint64); got=np.zeros(len(ent[n]),bool)
        for x in trh:
            h=x[n]; at=np.minimum(np.searchsorted(ent[n],h),len(ent[n])-1); ok=(ent[n][at]==h)
            idx=np.flatnonzero(ok); e=at[idx]; new=~got[e]
            pa[e[new]]=x[n-1][idx[new]]; sa[e[new]]=x[n-1][idx[new]+1]; got[e[new]]=True
            if got.all(): break
        par[n]=(pa,sa)
    print(n,len(ent[n]),flush=True)
def stats(xs):
    cand={n:np.zeros(len(ent[n])) for n in NS}; pres={n:np.zeros(len(ent[n])) for n in NS}; per=[]
    for x in xs:
        pr={n:np.isin(ent[n],x[n]) for n in NS}
        cd={}
        for n in NS:
            if n==NS[0]: cd[n]=np.ones(len(ent[n]),bool)
            else: cd[n]=np.isin(par[n][0],x[n-1])&np.isin(par[n][1],x[n-1])
        per.append((pr,cd))
        for n in NS: cand[n]+=cd[n]; pres[n]+=pr[n]
    return cand,pres,per
cand,pres,_=stats(trh)
_,_,per=stats(teh)
for n in NS:
    p=np.clip(pres[n]/np.maximum(cand[n],1),1e-3,1-1e-3)
    cost=0; nc=0
    for pr,cd in per:
        c=cd[n]; o=pr[n][c]; pp=p[c]
        cost+=-(np.log2(np.where(o,pp,1-pp))).sum(); nc+=c.sum()
    print(f'n={n} entries={len(ent[n])} cand/part={nc/len(per):.0f} bits/part={cost/len(per):.0f}')
