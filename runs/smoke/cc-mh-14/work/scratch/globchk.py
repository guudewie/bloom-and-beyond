import numpy as np, sys, pickle
sys.path.insert(0,'scratch'); from load import load; from index_h import hashes
P=load(); Q=pickle.load(open('scratch/queries.pkl','rb')); E=Q['E']
allg={}
for n in [4,5]:
    u=[np.unique(hashes(P[i],n)) for i in E]
    allg[n]=np.unique(np.concatenate(u)); print(n,len(allg[n]),flush=True)
allg[6]=np.load('scratch/df6_g.npy')
def has(n,h): 
    g=allg[n]; at=np.minimum(np.searchsorted(g,h),len(g)-1); return g[at]==h
for L in [6,10,16]:
    for c in ['absent','rare']:
        r={}
        for n in [4,5,6]:
            r[n]=np.mean([ (~has(n,hashes(q,n))).any() for q,_ in Q[L][c]])
        print(L,c,r)
