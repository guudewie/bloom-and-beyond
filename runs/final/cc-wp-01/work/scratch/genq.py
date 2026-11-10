import sys,random,pickle; sys.path.insert(0,'scratch')
from common import *
rng=random.Random(1)
EV=list(range(0,6926,7))
P=[part(i) for i in EV]
evset=set(EV)
others=[i for i in range(6926) if i not in evset]
N=len(P)
def bucket(c):
    if c==0: return 'absent'
    if c<=0.01*N: return 'rare'
    if c<=0.2*N: return 'medium'
    return 'common'
def sample(src,L):
    while True:
        t=src[rng.randrange(len(src))] if isinstance(src,list) and isinstance(src[0],bytes) else part(rng.choice(src))
        s=rng.randrange(len(t)-L)
        while s<len(t) and (t[s]&0xC0)==0x80: s+=1
        q=t[s:s+L]
        if len(q)<L: continue
        if s+L<len(t) and (t[s+L]&0xC0)==0x80: continue
        if 0 in q: continue
        return q
want=200
cells={}
for L in (6,10,16):
    for b in ('absent','rare','medium','common'): cells[(L,b)]=[]
    tries=0
    while any(len(cells[(L,b)])<want for b in ('rare','medium','common')) and tries<6000:
        tries+=1
        q=sample(P,L); c=sum(q in p for p in P); b=bucket(c)
        if len(cells[(L,b)])<want: cells[(L,b)].append(q)
    while len(cells[(L,'absent')])<want:
        q=sample(others,L)
        if not any(q in p for p in P): cells[(L,'absent')].append(q)
    print(L,{b:len(cells[(L,b)]) for b in ('absent','rare','medium','common')},tries,flush=True)
pickle.dump(cells,open('scratch/queries.pkl','wb'))
