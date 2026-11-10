import sys; sys.path.insert(0,'scratch')
from common import *
import random, pickle, time
rng=random.Random(1)
N=9423
ev=sorted(rng.sample(range(N),800))
evs=set(ev)
src=[i for i in range(N) if i not in evs]
texts=[part(i) for i in ev]
def sample(L):
    p=part(rng.choice(src))
    while True:
        s=rng.randrange(0,len(p)-L)
        q=p[s:s+L]
        try: q.decode()
        except: continue
        if b'\0' in q: continue
        return q
t=time.time()
cells={}
want=80
for L in (6,10,16):
    for g in ('absent','rare','medium','common'): cells[(L,g)]=[]
    tries=0
    while any(len(cells[(L,g)])<want for g in ('absent','rare','medium','common')) and tries<20000:
        tries+=1
        q=sample(L)
        df=sum(1 for x in texts if q in x)/len(texts)
        g='absent' if df==0 else 'rare' if df<=0.01 else 'medium' if df<=0.2 else 'common'
        if g=='common' and rng.random()>0.2/df: continue
        if len(cells[(L,g)])<want and q not in cells[(L,g)]: cells[(L,g)].append(q)
    print(L,{g:len(cells[(L,g)]) for g in ('absent','rare','medium','common')},tries,time.time()-t,flush=True)
pickle.dump((ev,cells),open('scratch/queries.pkl','wb'))
