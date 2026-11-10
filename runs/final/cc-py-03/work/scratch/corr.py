from common import *
import numpy as np
S=1000
idx=np.arange(0,9423,9423//S)[:S]
us=[np.unique(grams(np.frombuffer(part(i),np.uint8),4)) for i in idx]
G,C=np.unique(np.concatenate(us),return_counts=True)
p=C/S
mid=(p>=0.02)&(p<0.4)
Gm=G[mid]; print('mid grams',len(Gm))
# presence matrix grams x partitions (half for "train" clustering, half for eval)
Pm=np.zeros((len(Gm),S),bool)
for j,u in enumerate(us):
    Pm[np.searchsorted(Gm,u[np.isin(u,Gm)]),j]=True
tr=np.arange(0,S,2); ev=np.arange(1,S,2)
def fpr(assign,B):
    # for eval partitions: bit set if any gram in group present
    tot=0;fp=0
    for j in ev[:200]:
        bits=np.zeros(B,bool); bits[assign[Pm[:,j]]]=True
        ab=~Pm[:,j]
        tot+=ab.sum(); fp+=bits[assign[ab]].sum()
    return fp/tot
rng=np.random.default_rng(0)
for B in (20000,40000):
    a=rng.integers(0,B,len(Gm))
    print(B,'random',fpr(a,B))
    # minhash clustering on train half: signature = first partition index (in random perm) containing gram, 3 perms
    sig=[]
    for t in range(2):
        perm=rng.permutation(len(tr))
        M=Pm[:,tr][:,perm]
        sig.append(np.argmax(M,axis=1))
    key=sig[0]*len(tr)+sig[1]
    order=np.lexsort((p[mid],key))
    # group sizes ~ len/B consecutive grams
    a2=np.empty(len(Gm),np.int64); a2[order]=(np.arange(len(Gm))*B)//len(Gm)
    print(B,'minhash-sorted',fpr(a2,B))
