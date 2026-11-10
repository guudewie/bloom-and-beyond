import numpy as np, pickle
offs=np.load('scratch/offs.npy'); data=open('scratch/all.bin','rb').read()
EV=list(range(0,9423,10))
parts=[data[offs[i]:offs[i+1]] for i in EV]
cells,truth=pickle.load(open('scratch/queries.pkl','rb'))
def grams(b,n): return {b[i:i+n] for i in range(len(b)-n+1)}
allq=[q for v in cells.values() for q,_ in v]
need={n:set().union(*[grams(q,n) for q in allq]) for n in (3,4,5,6,8)}
pres={n:[] for n in need}
for b in parts:
    for n in need:
        pres[n].append({g for g in need[n] if g in b})
for ns in [(3,),(4,),(5,),(6,),(8,),(4,8)]:
    res=[]
    for key,qs in cells.items():
        rs=[]
        for qi,(q,_) in enumerate(qs):
            sk=pot=0
            for pi in range(len(parts)):
                if truth[key][qi,pi]: continue
                pot+=1
                if any(not grams(q,n)<=pres[n][pi] for n in ns if len(q)>=n): sk+=1
            rs.append(sk/pot)
        res.append(np.mean(rs))
    print(ns,' '.join('%.3f'%x for x in res),'mean %.4f'%np.mean(res))
