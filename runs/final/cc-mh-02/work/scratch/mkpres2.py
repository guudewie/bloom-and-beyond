import numpy as np, pickle, sys
sys.path.insert(0,'scratch/v'); from v1 import hashes
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
Q=pickle.load(open('scratch/queries2.pkl','rb')); EV=Q['EV']; cells=Q['cells']
NS=[4,5,6,8,10,12,16]
qs=[];sub=[]  # sub: list of (qi, n, start, hash)
for key,v in sorted(cells.items()):
    for q,_ in v:
        qi=len(qs); qs.append((key,q))
        b=np.frombuffer(q,np.uint8)
        for n in NS:
            h=hashes(b,n)
            for s,x in enumerate(h): sub.append((qi,n,s,x))
sub_q=np.array([x[0] for x in sub]); sub_n=np.array([x[1] for x in sub]); sub_h=np.array([x[3] for x in sub],np.uint64)
pres=np.zeros((len(EV),len(sub)),bool); qpres=np.zeros((len(EV),len(qs)),bool)
for pi,i in enumerate(EV):
    t=np.asarray(d[offs[i]:offs[i+1]]); tb=bytes(t)
    for n in NS:
        m=sub_n==n
        pres[pi,m]=np.isin(sub_h[m],hashes(t,n))
    qpres[pi]=[q in tb for _,q in qs]
    if pi%100==0: print(pi,flush=True)
# df from stats
df=np.zeros(len(sub)); occ=np.zeros(len(sub))
for n in NS:
    z=np.load(f'scratch/st{n}.npz'); g=z['g']; m=sub_n==n
    at=np.minimum(np.searchsorted(g,sub_h[m]),len(g)-1); hit=g[at]==sub_h[m]
    df[m]=np.where(hit,z['c'][at]/z['L'],0); occ[m]=np.where(hit,z['o'][at],0)
np.savez('scratch/pres2.npz',pres=pres,qpres=qpres,sub_q=sub_q,sub_n=sub_n,sub_h=sub_h,df=df,occ=occ)
pickle.dump(qs,open('scratch/qs2.pkl','wb'))
