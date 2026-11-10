import sys,json; sys.path.insert(0,'scratch')
from common import *
N=693
def H(p): p=np.clip(p,1e-9,1-1e-9); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
th=json.loads(sys.argv[1]); th={int(k):v for k,v in th.items()}
L=sorted(th)
D={}
for n in L:
    g=np.load(f'scratch/df{n}_g.npy'); p=np.load(f'scratch/df{n}_c.npy')/N
    D[n]=g[p>=th[n]]
S=list(range(1,6926,140))
pres={n:[] for n in D}; bl=[]
for i in S:
    b=part(i)
    for n in D:
        u=np.unique(codes(b,n))
        pres[n].append(np.r_[np.isin(D[n],u),True])
        if n==4: bl.append(len(u)-pres[n][-1][:-1].sum())
for n in D: pres[n]=np.array(pres[n])
tot=0
for n in L:
    P=pres[n][:,:-1]
    if n-1 in D:
        prev=D[n-1]; mask=(1<<np.uint64(8*(n-1)))-np.uint64(1)
        ks=[]
        for ch in (D[n]&mask, D[n]>>np.uint64(8)):
            at=np.minimum(np.searchsorted(prev,ch),len(prev)-1); ks.append(np.where(prev[at]==ch,at,len(prev)))
        cand=pres[n-1][:,ks[0]]&pres[n-1][:,ks[1]]
    else: cand=np.ones_like(P)
    pc=cand.mean(0); pa=np.where(cand.sum(0)>0,(cand&~P).sum(0)/np.maximum(cand.sum(0),1),0)
    cost=(pc*H(pa)).sum()*1.08+0  # ~8% rice overhead
    tot+=cost
    print(n,len(D[n]),'cost %.0f'%cost)
print('total exact bits %.0f  bloom items(4) %.0f -> bloom bits %.0f'%(tot,np.mean(bl),49500-tot))
