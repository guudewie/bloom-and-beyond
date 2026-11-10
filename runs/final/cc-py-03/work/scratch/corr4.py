from common import *
import numpy as np, time
S=1000
idx=np.arange(0,9423,9423//S)[:S]
us=[np.unique(grams(np.frombuffer(part(i),np.uint8),4)) for i in idx]
G,C=np.unique(np.concatenate(us),return_counts=True)
p=C/S
mid=(p>=0.05)&(p<0.99)
Gm=G[mid]; pm=p[mid]; print('grams',len(Gm))
Pm=np.zeros((len(Gm),S),bool)
for j,u in enumerate(us):
    Pm[np.searchsorted(Gm,u[np.isin(u,Gm)]),j]=True
tr=np.arange(0,S,2); ev=np.arange(1,S,2)
Mt=Pm[:,tr]
def H(d): d=np.clip(d,1e-6,1-1e-6); return -(d*np.log2(d)+(1-d)*np.log2(1-d))
def fpr(assign,B):
    tot=0;fp=0;bits=0
    for j in ev[:150]:
        b=np.zeros(B,bool); b[assign[Pm[:,j]]]=True
        ab=~Pm[:,j]; w=pm[ab]
        tot+=w.sum(); fp+=(b[assign[ab]]*w).sum()
    # cost: per-group density on eval set
    d=np.zeros(B); 
    for j in ev[:150]:
        b=np.zeros(B,bool); b[assign[Pm[:,j]]]=True; d+=b
    d/=150
    return round(fp/tot,4), int(H(d).sum())
rng=np.random.default_rng(0)
keys=[]
for t in range(6):
    perm=rng.permutation(len(tr)); keys.append(np.argmax(Mt[:,perm],axis=1))
def greedy(order,T,a=None,g0=0,rows=None):
    lim=T*len(tr); a=np.full(len(Gm),-1) if a is None else a
    g=g0-1; cur=None
    for i in order:
        row=Mt[i]
        if cur is not None:
            nu=cur|row
            if nu.sum()<=lim: cur=nu; a[i]=g; continue
        g+=1; cur=row.copy(); a[i]=g
    return a,g+1
for T in (0.4,0.5,0.6):
    a,ng=greedy(np.lexsort((keys[1],keys[0])),T)
    print('lex2',T,ng,fpr(a,ng),flush=True)
    # bucket-first: groups by (k0,k1) exact, then (k2,k3), leftovers lex
    a=np.full(len(Gm),-1); g0=0
    for (x,y) in ((0,1),(2,3),(4,5)):
        rem=np.flatnonzero(a<0)
        key=keys[x][rem]*len(tr)+keys[y][rem]
        _,inv,cnt=np.unique(key,return_inverse=True,return_counts=True)
        multi=cnt[inv]>1
        sub=rem[multi]; o=sub[np.argsort(key[multi],kind='stable')]
        # greedy within same key only
        kk=key[multi][np.argsort(key[multi],kind='stable')]
        lim=T*len(tr); cur=None; prevk=None; g=g0-1
        for i,k in zip(o,kk):
            row=Mt[i]
            if cur is not None and k==prevk:
                nu=cur|row
                if nu.sum()<=lim: cur=nu; a[i]=g; continue
                else:
                    # bucket overflow: leave unassigned for later passes
                    continue
            g+=1; cur=row.copy(); a[i]=g; prevk=k
        # singletons that are alone in their group: unassign
        gs,gc=np.unique(a[a>=g0],return_counts=True)
        lone=np.isin(a,gs[gc==1]); a[lone]=-1
        # renumber
        u,newa=np.unique(a[a>=0],return_inverse=True); a[a>=0]=newa; g0=len(u)
    rem=np.flatnonzero(a<0)
    o=rem[np.lexsort((keys[1][rem],keys[0][rem]))]
    a,ng=greedy(o,T,a,g0)
    print('bucket',T,ng,fpr(a,ng),flush=True)
for B in (20000,30000,40000):
    print('random',B,fpr(rng.integers(0,B,len(Gm)),B))
