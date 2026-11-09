import pickle, numpy as np
S=pickle.load(open('sample.pkl','rb'))[::3]
Q=pickle.load(open('queries.pkl','rb'))
sets={}
for n in (3,4,5,6,8):
    sets[n]=[set(p[i:i+n] for i in range(len(p)-n+1)) for p in S]
    print('built',n,flush=True)
for (L,g),qs in sorted(Q.items()):
    out=[]
    for n in (3,4,5,6,8):
        if n>L: out.append(float('nan')); continue
        rs=[]
        for q in qs[:60]:
            grams=[q[i:i+n] for i in range(L-n+1)]
            pot=rej=0
            for p,st in zip(S,sets[n]):
                if q in p: continue
                pot+=1; rej+= any(x not in st for x in grams)
            if pot: rs.append(rej/pot)
        out.append(np.mean(rs))
    print(L,g,' '.join(f'{x:.3f}' for x in out),flush=True)
