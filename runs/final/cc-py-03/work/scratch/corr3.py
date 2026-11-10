from common import *
import numpy as np, time
S=1000
idx=np.arange(0,9423,9423//S)[:S]
us=[np.unique(grams(np.frombuffer(part(i),np.uint8),4)) for i in idx]
G,C=np.unique(np.concatenate(us),return_counts=True)
p=C/S
mid=(p>=0.02)&(p<0.99)
Gm=G[mid]; pm=p[mid]; print('grams',len(Gm))
Pm=np.zeros((len(Gm),S),bool)
for j,u in enumerate(us):
    Pm[np.searchsorted(Gm,u[np.isin(u,Gm)]),j]=True
tr=np.arange(0,S,2); ev=np.arange(1,S,2)
Mt=Pm[:,tr]
def fpr(assign,B):
    tot=0;fp=0;dens=0
    for j in ev[:150]:
        bits=np.zeros(B,bool); bits[assign[Pm[:,j]]]=True
        ab=~Pm[:,j]; w=pm[ab]
        tot+=w.sum(); fp+=(bits[assign[ab]]*w).sum(); dens+=bits.mean()
    return round(fp/tot,4), round(dens/150,3)
rng=np.random.default_rng(0)
keys=[]
for t in range(2):
    perm=rng.permutation(len(tr)); keys.append(np.argmax(Mt[:,perm],axis=1))
order=np.lexsort((keys[1],keys[0]))
def window(order,T,W):
    a=np.empty(len(Gm),np.int64); lim=T*len(tr)
    cur=np.zeros((0,len(tr)),bool); ids=[]; ng=0
    for i in order:
        row=Mt[i]
        if len(ids):
            nu=cur|row; c=nu.sum(1); inc=c-cur.sum(1)
            ok=c<=lim
            if ok.any():
                k=np.flatnonzero(ok)[np.argmin(inc[ok])]
                cur[k]=nu[k]; a[i]=ids[k]; continue
        if len(ids)>=W:
            cur=cur[1:]; ids=ids[1:]
        cur=np.vstack([cur,row[None]]); ids.append(ng); a[i]=ng; ng+=1
    return a,ng
for T,W in ((0.45,1),(0.6,1),(0.45,8),(0.6,8),(0.6,32)):
    t=time.time(); a,ng=window(order,T,W)
    print(T,W,'groups',ng,fpr(a,ng),'random same B',fpr(rng.integers(0,ng,len(Gm)),ng),round(time.time()-t,1),flush=True)
