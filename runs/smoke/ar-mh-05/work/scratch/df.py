import pickle,numpy as np,sys
from grams import ghash
S=pickle.load(open('sample10.pkl','rb'))
for L in [4,6,8,10,16]:
    u=[np.unique(ghash(p,L)) for p in S]
    nd=np.mean([len(x) for x in u])
    k,c=np.unique(np.concatenate(u),return_counts=True)
    f=c/len(S)
    print(L,'distinct/part %.0f'%nd,'total',len(k), ' '.join('>=%g:%d'%(t,(f>=t).sum()) for t in [0.01,0.05,0.1,0.2,0.5,0.9]),flush=True)
    np.save('df%d.npy'%L,np.stack([k,c.astype(np.uint64)]))
