import numpy as np, pickle, random, sys
sys.path.insert(0,'scratch/v'); from v1 import hashes
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
Q=pickle.load(open('scratch/queries.pkl','rb')); EV=Q['EV']
texts=[bytes(d[offs[i]:offs[i+1]]) for i in EV]; P=len(texts)
rng=random.Random(7)
def cont(b): return (b & 0xC0)==0x80
cells={}
for L in (6,10,16):
    z=np.load(f'scratch/st{L}.npz'); g=z['g']; c=z['c']
    pool=set()
    while len(pool)<50000:
        t=texts[rng.randrange(P)]; s=rng.randrange(len(t)-L)
        if cont(t[s]) or cont(t[s+L]): continue
        pool.add(t[s:s+L])
    pool=sorted(pool)
    hs=np.array([hashes(np.frombuffer(q,np.uint8),L)[0] for q in pool])
    at=np.minimum(np.searchsorted(g,hs),len(g)-1); df=np.where(g[at]==hs,c[at],0)/347
    groups={'rare':[q for q,f in zip(pool,df) if f<=0.006],'medium':[q for q,f in zip(pool,df) if 0.015<f<=0.18],'common':[q for q,f in zip(pool,df) if f>0.22]}
    for gname,lst in groups.items():
        rng.shuffle(lst); out=[]
        for q in lst:
            cnt=sum(1 for t in texts if q in t); f=cnt/P
            ok={'rare':0<cnt and f<=0.01,'medium':0.01<f<=0.2,'common':f>0.2}[gname]
            if ok: out.append((q,cnt))
            if len(out)==100: break
        cells[(L,gname)]=out
    cells[(L,'absent')]=Q['cells'][(L,'absent')]
    print(L,{k:len(v) for k,v in cells.items()},flush=True)
pickle.dump({'EV':EV,'cells':cells},open('scratch/queries2.pkl','wb'))
for k,v in sorted(cells.items()): print(k, 1-np.mean([c for _,c in v])/P)
