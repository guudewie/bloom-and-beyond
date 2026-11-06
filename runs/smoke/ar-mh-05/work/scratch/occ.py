import pickle,numpy as np
from grams import ghash
S=pickle.load(open('sample10.pkl','rb'))
for L in [5,6,8,10,16]:
    if L==5:
        continue
    k,c=np.load('df%d.npy'%L); f=c/len(S)
    allh=np.concatenate([ghash(p,L) for p in S[::7]])
    hk,hc=np.unique(allh,return_counts=True)
    ff=f[np.searchsorted(k,hk)]
    m=ff>0.2
    w=hc[m]/hc[m].sum(); order=np.argsort(-w); cw=np.cumsum(w[order])
    print(L,'common distinct',m.sum(),' coverage by top K:',' '.join('%d:%.2f'%(K,cw[min(K,len(cw))-1]) for K in [1000,3000,10000,20000,40000]))
    m2=(ff>0.01)&(ff<=0.2); w=hc[m2]/hc[m2].sum(); cw=np.cumsum(np.sort(w)[::-1])
    print(L,'medium distinct',m2.sum(),' coverage by top K:',' '.join('%d:%.2f'%(K,cw[min(K,len(cw))-1]) for K in [1000,3000,10000,20000,40000,100000]))
