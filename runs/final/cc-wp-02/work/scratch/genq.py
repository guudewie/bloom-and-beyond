import numpy as np, pickle, random
offs=np.load('scratch/offs.npy'); raw=open('scratch/all.bin','rb').read()
P=lambda i: raw[offs[i]:offs[i+1]]
rng=random.Random(1)
ev=sorted(rng.sample(range(6926),1000)); evs=set(ev)
evt=[P(i) for i in ev]
other=[i for i in range(6926) if i not in evs]
def sample(L, pool):
    while True:
        t=P(rng.choice(pool)); s=rng.randrange(0,len(t)-L)
        while s<len(t) and (t[s]&0xC0)==0x80: s+=1
        q=t[s:s+L]
        if len(q)<L: continue
        if L<len(t)-s and (t[s+L]&0xC0)==0x80: continue
        if b'\x00' in q: continue
        return q
def df(q, lim=None):
    ts=evt if lim is None else evt[:lim]
    return sum(1 for t in ts if q in t)
Q=[]
for L in (6,10,16):
    want={'absent':100,'rare':100,'medium':100,'common':100}; got={k:[] for k in want}
    tries=0
    while any(len(got[k])<want[k] for k in want):
        tries+=1
        q=sample(L, ev if tries%2 else other)
        d100=df(q,100)
        if d100>=10:  # potentially common
            if len(got['common'])>=want['common'] and len(got['medium'])>=want['medium']: continue
        elif d100==0:
            if len(got['absent'])>=want['absent'] and len(got['rare'])>=want['rare'] and len(got['medium'])>=want['medium']: continue
        else:
            if len(got['medium'])>=want['medium'] and len(got['rare'])>=want['rare'] and len(got['common'])>=want['common']: continue
        d=df(q)
        g='absent' if d==0 else 'rare' if d<=10 else 'medium' if d<=200 else 'common'
        if len(got[g])<want[g] and q not in got[g]: got[g].append(q)
    print(L,tries,{k:len(v) for k,v in got.items()},flush=True)
    for g,v in got.items():
        for q in v: Q.append((L,g,q))
pickle.dump({'ev':ev,'Q':Q},open('scratch/queries.pkl','wb'))
