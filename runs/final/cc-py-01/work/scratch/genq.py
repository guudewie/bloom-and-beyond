import sys, random, pickle; sys.path.insert(0,'scratch')
from common import *
U=list(range(0,9423,9)); P=[part(i) for i in U]; nU=len(P)
rng=random.Random(int(sys.argv[1]) if len(sys.argv)>1 else 1)
def sample(src):
    while True:
        p=part(rng.choice(src)); L=rng.choice([6,10,16])
        s=rng.randrange(0,len(p)-L-1)
        if p[s]&0xC0==0x80 or p[s+L]&0xC0==0x80: continue
        q=p[s:s+L]
        if b'\x00' in q: continue
        return L,q
want=100; cells={}; out=[]; seen=set()
notU=[i for i in range(9423) if i%9]
tries=0
while any(len(cells.get((L,g),[]))<want for L in (6,10,16) for g in ('absent','rare','medium','common')) and tries<40000:
    tries+=1
    absent_try = tries%2==0
    L,q=sample(notU if absent_try else U)
    if q in seen: continue
    seen.add(q)
    # quick
    row=np.fromiter((q in p for p in P),dtype=bool,count=nU)
    df=row.mean()
    g='absent' if df==0 else 'rare' if df<=0.01 else 'medium' if df<=0.2 else 'common'
    lst=cells.setdefault((L,g),[])
    if len(lst)<want: lst.append(len(out)); out.append((L,g,q,row))
    if tries%500==0: print(tries,{k:len(v) for k,v in cells.items()},flush=True)
pickle.dump(out,open(f'scratch/queries{sys.argv[1] if len(sys.argv)>1 else 1}.pkl','wb'))
for k,v in sorted(cells.items()):
    print(k,len(v),np.mean([1-out[i][3].mean() for i in v]))
