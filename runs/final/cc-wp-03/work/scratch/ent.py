import numpy as np
from common import *
S=list(range(0,6926,10)); N=len(S)
def raw(buf,n):
    w=len(buf)-n+1; h=np.zeros(w,dtype=np.uint64)
    for j in range(n): h|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return h
NS=range(1,8)
U={n:[] for n in NS}
for i in S:
    b=parr(i)
    for n in NS: U[n].append(np.unique(raw(b,n)))
D={};DF={}
for n in NS:
    g,c=np.unique(np.concatenate(U[n]),return_counts=True)
    keep=c>=2; D[n]=g[keep]; DF[n]=c[keep]
    print(n,'dict',len(D[n]),flush=True)
def H(p):
    p=np.clip(p,1e-12,1-1e-12); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
cand={n:np.zeros(len(D[n]),np.int64) for n in NS}
pre={};suf={}
for n in NS:
    if n==1: continue
    m=np.uint64((1<<(8*(n-1)))-1)
    pre[n]=np.searchsorted(D[n-1],D[n]&m); suf[n]=np.searchsorted(D[n-1],D[n]>>np.uint64(8))
for k,i in enumerate(S):
    pres={}
    for n in NS:
        u=U[n][k]; idx=np.searchsorted(u,D[n]); idx[idx>=len(u)]=0
        pres[n]=u[idx]==D[n]
        if n>1: cand[n]+= pres[n-1][pre[n]] & pres[n-1][suf[n]]
    if k==0:
        for n in NS: print(n,'present-in-dict',pres[n].sum(),'distinct',len(U[n][k]))
for n in NS:
    df=DF[n]/N
    unc=H(df).sum()
    if n>1:
        cc=cand[n]; ok=cc>0
        con=(cc[ok]*H(DF[n][ok]/cc[ok])).sum()/N
        print(n,'uncond bits/part %.0f'%unc,'cond %.0f'%con,'avg cand %.0f'%(cc.sum()/N),'avg present %.0f'%(DF[n].sum()/N))
    else: print(n,'uncond %.0f'%unc)
