import numpy as np, pickle, random
from load import partitions
from common import hcodes
ev=[];other=[]
for i,(p,t) in enumerate(partitions()):
    if i%10==0: ev.append(t)
    elif i%10==5: other.append(t)
pickle.dump(ev,open('ev.pkl','wb'))
rng=random.Random(1)
def boundary_ok(t,s,L):
    if s+L>len(t): return False
    if (t[s]&0xC0)==0x80: return False
    if s+L<len(t) and (t[s+L]&0xC0)==0x80: return False
    return b'\x00' not in t[s:s+L]
Q={}
for L in (6,10,16):
    sets=[np.unique(hcodes(t,L)) for t in ev]
    g,c=np.unique(np.concatenate(sets),return_counts=True); del sets
    N=len(ev)
    def df(q):
        h=hcodes(q,L)[0]; k=np.searchsorted(g,h)
        return c[k]/N if k<len(g) and g[k]==h else 0.0
    bins={'rare':[], 'medium':[], 'common':[], 'absent':[]}
    tries=0
    while min(len(bins[k]) for k in ('rare','medium','common'))<100 and tries<400000:
        tries+=1
        t=ev[rng.randrange(N)]; s=rng.randrange(len(t)-L)
        if not boundary_ok(t,s,L): continue
        q=t[s:s+L]; d=df(q)
        k='rare' if d<=0.01 else 'medium' if d<=0.2 else 'common'
        if len(bins[k])<100: bins[k].append(q)
    while len(bins['absent'])<100:
        t=other[rng.randrange(len(other))]; s=rng.randrange(len(t)-L)
        if not boundary_ok(t,s,L): continue
        q=t[s:s+L]
        if df(q)==0: bins['absent'].append(q)
    print(L,tries,{k:len(v) for k,v in bins.items()})
    for k,v in bins.items(): Q[(L,k)]=v
# exact containment
truth={}
for key,qs in Q.items():
    truth[key]=[np.array([q in t for t in ev]) for q in qs]
    print(key, np.mean([x.mean() for x in truth[key]]))
pickle.dump((Q,truth),open('queries.pkl','wb'))
