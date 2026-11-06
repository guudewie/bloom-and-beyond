import pickle,numpy as np
from grams import ghash
S=pickle.load(open('sample10.pkl','rb'))
rng=np.random.default_rng(0)
for L in [6,10,16]:
    k,c=np.load('df%d.npy'%L)
    f=c/len(S)
    for lo,hi in [(0.2,1.01),(0.01,0.2)]:
        m=(f>lo)&(f<=hi)
        print(L,lo,'uniform-distinct mean df %.3f'%f[m].mean(),end=' ')
        # occurrence weighted
        hs=[]
        for _ in range(4000):
            p=S[rng.integers(len(S))]; i=rng.integers(len(p)-L)
            hs.append(ghash(p[i:i+L],L)[0])
        hs=np.array(hs,dtype=np.uint64)
        idx=np.searchsorted(k,hs); idx=np.minimum(idx,len(k)-1)
        ff=f[idx]; mm=(ff>lo)&(ff<=hi)
        print('occ-weighted mean df %.3f (share %.2f)'%(ff[mm].mean(),mm.mean()))
