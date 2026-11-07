import pickle,numpy as np,sys
sel,qs,rows=pickle.load(open('scratch/data.pkl','rb'))
sel=sel[:400]; rows=[r[:400] for r in rows]
for N in (4,5,6):
    sets=[set(p[i:i+N] for i in range(len(p)-N+1)) for p in sel]
    print(N,np.mean([len(s) for s in sets]))
    cells={}
    for q,r in zip(qs,rows):
        if len(q)<N: continue
        gs=[q[i:i+N] for i in range(len(q)-N+1)]
        ans=np.array([all(g in s for g in gs) for s in sets])
        n=(~r).sum()
        if n==0: continue
        f=r.mean(); g='absent' if f==0 else 'rare' if f<=.01 else 'med' if f<=.2 else 'common'
        cells.setdefault((len(q),g),[]).append((~ans&~r).sum()/n)
    print(N,np.mean([np.mean(v) for v in cells.values()]),{k:round(np.mean(v),2) for k,v in sorted(cells.items())})
