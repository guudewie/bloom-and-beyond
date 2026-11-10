import numpy as np, pickle, random
from common import *
S=list(range(3,6926,10))  # eval partitions (offset from train subsample of baseline)
texts=[part(i) for i in S]
rng=random.Random(7)
out={}
for L in [6,10,16]:
    us=[np.unique(grams(np.frombuffer(t,np.uint8),L)) for t in texts]
    g,c=np.unique(np.concatenate(us),return_counts=True)
    del us
    buckets={'rare':[], 'medium':[], 'common':[], 'absent':[]}
    seen=set()
    tries=0
    while min(len(v) for v in buckets.values())<100 and tries<3_000_000:
        tries+=1
        t=texts[rng.randrange(len(texts))]
        p=rng.randrange(len(t)-L)
        q=t[p:p+L]
        if t.count(q)>1 and rng.random()>1.0/t.count(q): continue
        try: q.decode()
        except: continue
        if q in seen: continue
        seen.add(q)
        if rng.random()<0.25 and len(buckets['absent'])<100:
            # mutate one char
            s=list(q.decode()); k=rng.randrange(len(s)); s[k]=rng.choice('abcdefghijklmnopqrstuvwxyzETAOIN etaoin0123')
            q2=''.join(s).encode()
            if len(q2)==L and not any(q2 in x for x in texts): buckets['absent'].append(q2)
            continue
        h=grams(np.frombuffer(q,np.uint8),L)[0]
        k=np.searchsorted(g,h); df=c[k]/len(S)
        b='rare' if df<=0.01 else 'medium' if df<=0.2 else 'common'
        if len(buckets[b])<100: buckets[b].append(q)
    print(L,tries,{k:len(v) for k,v in buckets.items()},flush=True)
    for b,v in buckets.items(): out[(L,b)]=v
# truth
truth={}
for key,qs in out.items():
    truth[key]=np.array([[q in t for t in texts] for q in qs])
    print(key, truth[key].mean(), flush=True)
pickle.dump((S,out,truth),open('queries2.pkl','wb'))
