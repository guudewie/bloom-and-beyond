import pickle,numpy as np
from grams import ghash
S=pickle.load(open('sample10.pkl','rb'))[::3]
cells=pickle.load(open('queries.pkl','rb'))
truth=pickle.load(open('truth.pkl','rb'))
for n in [3,4,5,6,8]:
    sets=[set(np.unique(ghash(p,n)).tolist()) for p in S]
    out=[]
    for k in sorted(cells):
        sc=[]
        for q,tr in zip(cells[k],truth[k]):
            tr=tr[::3]
            if len(q)<n: continue
            g=set(ghash(q,n).tolist())
            pr=np.array([not g<=s for s in sets])
            pot=(~tr).sum()
            if pot: sc.append((pr&~tr).sum()/pot)
        out.append('%s%d:%.2f'%(k[1][:3],k[0],np.mean(sc)))
    print(n,' '.join(out),flush=True)
