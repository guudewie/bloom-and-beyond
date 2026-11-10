import numpy as np, pickle
offs=np.load('scratch/offs.npy'); raw=open('scratch/all.bin','rb').read()
d=pickle.load(open('scratch/queries.pkl','rb')); T=np.load('scratch/truth.npy')
NE=200; ev=d['ev'][:NE]; T=T[:,:NE]
texts=[raw[offs[i]:offs[i+1]] for i in ev]
for n in (3,4,5,6):
    sets=[set(t[i:i+n] for i in range(len(t)-n+1)) for t in texts]
    cells={}
    for qi,(L,g,q) in enumerate(d['Q']):
        grams=[q[i:i+n] for i in range(len(q)-n+1)]
        r=np.array([all(x in s for x in grams) for s in sets]); sk=~T[qi]
        if sk.sum(): cells.setdefault((L,g),[]).append((~r&sk).sum()/sk.sum())
    print(n, ' '.join('%d%s %.2f'%(k[0],k[1][:2],np.mean(v)) for k,v in sorted(cells.items())), 'mean %.3f'%np.mean([np.mean(v) for v in cells.values()]),flush=True)
