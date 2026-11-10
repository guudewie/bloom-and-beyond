import sys; sys.path.insert(0,'scratch')
from common import *
S=list(range(0,9423,31)); N=len(S)
T=float(sys.argv[1]) if len(sys.argv)>1 else 0.2
levels=[4,6,10,16]
texts=[part(i) for i in S]
V={}; P={}
for n in levels:
    sets=[np.unique(hgrams(t,n)) for t in texts]
    g,c=np.unique(np.concatenate(sets),return_counts=True)
    v=g[c>=T*N]; V[n]=v
    X=np.zeros((N,len(v)),bool)
    for j,s in enumerate(sets):
        k=np.minimum(np.searchsorted(s,v),len(s)-1); X[j]=s[k]==v
    P[n]=X
# need parent mapping: for each vocab string, find substrings. Need the actual strings: recover by scanning texts
def strings_for(n):
    want=set(V[n].tolist()); found={}
    for t in texts:
        h=hgrams(t,n); idx=np.flatnonzero(np.isin(h,V[n]))
        for i in idx:
            hv=int(h[i])
            if hv not in found: found[hv]=t[i:i+n]
        if len(found)==len(want): break
    return [found[int(x)] for x in V[n]]
Hs=lambda p: np.where((p>0)&(p<1),-(p*np.log2(np.clip(p,1e-12,1))+(1-p)*np.log2(np.clip(1-p,1e-12,1))),0)
prev=None
for li,n in enumerate(levels):
    X=P[n]; p=X.mean(0)
    if li==0:
        print(n,len(V[n]),'uncond H',Hs(p).sum()); prev=n; continue
    strs=strings_for(n); m=prev
    idx={int(h):i for i,h in enumerate(V[m])}
    par=[]
    for s in strs:
        hs=hgrams(s,m); par.append([idx.get(int(h),-1) for h in hs])
    allp=np.ones((N,len(strs)),bool)
    for k,pl in enumerate(par):
        ok=[q for q in pl if q>=0]
        if ok: allp[:,k]=P[m][:,ok].all(1)
    f=allp.mean(0); pc=np.where(f>0,X.sum(0)/np.maximum(allp.sum(0),1),0)
    print(n,len(V[n]),'uncond H',Hs(p).sum(),'cond H',(f*Hs(pc)).sum(), 'missing parents',sum(any(q<0 for q in pl) for pl in par))
    prev=n
