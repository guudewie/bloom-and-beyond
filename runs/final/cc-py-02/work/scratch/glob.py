import sys, pickle; sys.path.insert(0,'scratch')
from common import *
corpus_ids,Q,cell,T=pickle.load(open('scratch/truth.pkl','rb'))
for n in (4,5):
    S=np.unique(np.concatenate([np.unique(grams(parr(i),n)) for i in corpus_ids]))
    print(n,'distinct over corpus',len(S),flush=True)
    for L in (6,10,16):
        for g in ('absent','rare'):
            qs=[q for q,c in zip(Q,cell) if c==(L,g)]
            hit=0
            for q in qs:
                c=grams(np.frombuffer(q,np.uint8),n)
                if not np.isin(c,S).all(): hit+=1
            print(n,L,g,hit/len(qs))
