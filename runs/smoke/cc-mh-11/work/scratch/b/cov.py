import numpy as np,pickle
G=np.load('scratch/b/G4.npy');g,c=np.unique(G,return_counts=True)
np.save('scratch/b/g4u.npy',g);np.save('scratch/b/g4c.npy',c)
Q=pickle.load(open('scratch/b/q.pkl','rb'))
def df(b):
    x=int.from_bytes(b,'little');i=np.searchsorted(g,x)
    return c[i] if i<len(g) and g[i]==x else 0
for L in (6,10,16):
    for cell,qs in Q[L].items():
        mins=[min(df(q[i:i+4]) for i in range(len(q)-3)) for q in qs]
        print(L,cell,[round(float(np.mean([m<=T for m in mins])),2) for T in (0,1,8,32,70,300,1000)])
