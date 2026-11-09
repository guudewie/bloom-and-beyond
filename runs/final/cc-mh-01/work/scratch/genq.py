import pickle, random
from load import partitions
S=pickle.load(open('sample.pkl','rb'))   # eval partitions (i%17==0)
H=[p for i,p in enumerate(partitions()) if i%17==5][:200]  # held-out for absent queries
rnd=random.Random(1)
def sub(texts,L):
    while True:
        t=rnd.choice(texts); i=rnd.randrange(len(t)-L)
        q=t[i:i+L]
        try: q.decode()
        except: continue
        if b'\x00' in q: continue
        return q
cells={}
need=150
for L in (6,10,16):
    for g in ('absent','rare','medium','common'): cells[(L,g)]=[]
    tries=0
    while any(len(cells[(L,g)])<need for g in ('rare','medium','common','absent')):
        tries+=1
        src = H if tries%2 else S
        q=sub(src,L)
        df=sum(q in p for p in S)/len(S)
        g='absent' if df==0 else 'rare' if df<=0.01 else 'medium' if df<=0.2 else 'common'
        if len(cells[(L,g)])<need and q not in cells[(L,g)]: cells[(L,g)].append(q)
    print(L,tries,{g:len(cells[(L,g)]) for g in ('absent','rare','medium','common')},flush=True)
pickle.dump(cells,open('queries.pkl','wb'))
