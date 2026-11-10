from common import *
import numpy as np, time
S=1000
idx=np.arange(0,9423,9423//S)[:S]
us=[np.unique(grams(np.frombuffer(part(i),np.uint8),4)) for i in idx]
G,C=np.unique(np.concatenate(us),return_counts=True)
p=C/S
mid=(p>=0.01)&(p<0.4)
Gm=G[mid]; pm=p[mid]; print('mid grams',len(Gm))
Pm=np.zeros((len(Gm),S),bool)
for j,u in enumerate(us):
    Pm[np.searchsorted(Gm,u[np.isin(u,Gm)]),j]=True
tr=np.arange(0,S,2); ev=np.arange(1,S,2)
def fpr(assign,B):
    tot=0;fp=0
    for j in ev[:150]:
        bits=np.zeros(B,bool); bits[assign[Pm[:,j]]]=True
        ab=~Pm[:,j]
        w=pm[ab]  # weight by df (query relevance proxy)
        tot+=w.sum(); fp+=(bits[assign[ab]]*w).sum()
    return fp/tot
rng=np.random.default_rng(0)
B=25000
print('random',fpr(rng.integers(0,B,len(Gm)),B))
Mt=Pm[:,tr]
def mh(k):
    out=[]
    for t in range(k):
        perm=rng.permutation(len(tr))
        out.append(np.argmax(Mt[:,perm],axis=1)+ (~Mt.any(1))*len(tr))
    return out
sig=mh(4)
def chunk(order,B):
    a=np.empty(len(Gm),np.int64); a[order]=(np.arange(len(Gm))*B)//len(Gm); return a
print('mh2',fpr(chunk(np.lexsort((sig[1],sig[0])),B),B))
print('mh4',fpr(chunk(np.lexsort((sig[3],sig[2],sig[1],sig[0])),B),B))
# chunk with weight: group sizes so that each group's union density ~ similar: greedy fill by union density on train
def greedy(order,target):
    a=np.empty(len(Gm),np.int64); g=0; cur=np.zeros(len(tr),bool)
    for i in order:
        nu=cur|Mt[i]
        if cur.any() and nu.mean()>target:
            g+=1; cur=Mt[i].copy()
        else: cur=nu
        a[i]=g
    return a,g+1
t=time.time()
for target in (0.3,0.4,0.5):
    a,ng=greedy(np.lexsort((sig[1],sig[0])),target)
    print('greedy',target,ng,fpr(a,ng),time.time()-t)
