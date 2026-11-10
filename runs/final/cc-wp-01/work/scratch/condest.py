import sys; sys.path.insert(0,'scratch')
from common import *
N=693
def H(p): p=np.clip(p,1e-9,1-1e-9); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
th=float(sys.argv[1])
D={}
for n in range(4,9):
    g=np.load(f'scratch/df{n}_g.npy'); p=np.load(f'scratch/df{n}_c.npy')/N
    D[n]=g[p>=th]
S=list(range(1,6926,100))
pres={n:[] for n in D}
for i in S:
    b=part(i)
    for n in D:
        pres[n].append(np.isin(D[n],np.unique(codes(b,n))))
for n in D: pres[n]=np.array(pres[n])  # parts x entries
tot_plain=0; tot_cond=0
for n in range(4,9):
    P=pres[n]; p=P.mean(0); plain=H(p).sum()
    if n>4:
        mask=(1<<np.uint64(8*(n-1)))-np.uint64(1)
        L=np.searchsorted(D[n-1],D[n]&mask); R=np.searchsorted(D[n-1],D[n]>>np.uint64(8))
        assert (D[n-1][L]==(D[n]&mask)).all() and (D[n-1][R]==(D[n]>>np.uint64(8))).all()
        cand=pres[n-1][:,L]&pres[n-1][:,R]
        pc=cand.mean(0); pa=np.where(pc>0,(cand&P).sum(0)/np.maximum(cand.sum(0),1),1)
        cond=(pc*H(pa)).sum()
    else: cond=plain
    tot_plain+=plain; tot_cond+=cond
    print(n,len(D[n]),'plain %.0f cond %.0f'%(plain,cond))
print('total',tot_plain,tot_cond)
