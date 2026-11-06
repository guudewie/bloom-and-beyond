import pickle,numpy as np
from grams import ghash
S=pickle.load(open('sample10.pkl','rb'))
for L in [4,6,8,10,16]:
    k,c=np.load('df%d.npy'%L); f=c/len(S)
    rows=[]
    for p in S[:40]:
        u=np.unique(ghash(p,L)); ff=f[np.searchsorted(k,u)]
        rows.append([((ff>lo)&(ff<=hi)).sum() for lo,hi in [(0,0.0015),(0.0015,0.01),(0.01,0.05),(0.05,0.2),(0.2,0.5),(0.5,0.9),(0.9,1)]])
    print(L, np.mean(rows,0).astype(int), 'in partition only(df=1)')
