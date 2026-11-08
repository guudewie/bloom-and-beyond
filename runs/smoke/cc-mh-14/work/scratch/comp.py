import sys, numpy as np
sys.path.insert(0,'scratch'); from load import load; import v4
P=load(); E=np.load('scratch/E.npy')
S=[P[i] for i in E[::10]]
# df of 4-grams
u=[np.unique(v4.all_hashes(b,[4])[4]) for b in S]
g,c=np.unique(np.concatenate(u),return_counts=True)
for t in [0.4,0.2,0.1]:
  d4=g[c>=t*len(S)]
  for i in [0,100,300]:
    b=S[i]; hs=v4.all_hashes(b,[4,5,6,8])
    in4=np.isin(hs[4],d4)
    out=[]
    for n in [5,6,8]:
        ok=np.ones(len(hs[n]),bool)
        for j in range(n-3): ok&=in4[j:j+len(hs[n])]
        out.append((n,len(np.unique(hs[n])),len(np.unique(hs[n][ok]))))
    print(t,len(b),out)
