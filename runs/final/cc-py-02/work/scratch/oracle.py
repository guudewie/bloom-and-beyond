import sys, pickle; sys.path.insert(0,'scratch')
from common import *
corpus_ids,cells=pickle.load(open('scratch/queries.pkl','rb'))
ids=corpus_ids[::3]
texts=[part(i) for i in ids]
sets={}
for n in (3,4,5,6,8):
    sets[n]=[set(grams(np.frombuffer(t,np.uint8),n).tolist()) for t in texts]
    print('built',n,flush=True)
for (L,g),qs in sorted(cells.items()):
    res={}
    for n in (3,4,5,6,8):
        sk=pot=0
        for q,_ in qs:
            qa=np.frombuffer(q,np.uint8)
            if len(q)<n: continue
            qg=set(grams(qa,n).tolist())
            for t,S in zip(texts,sets[n]):
                if q in t: continue
                pot+=1; sk+= not qg<=S
        res[n]=round(sk/max(pot,1),3)
    print(L,g,res,flush=True)
