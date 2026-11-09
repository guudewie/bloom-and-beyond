import numpy as np, pickle, random
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
EV=np.arange(3,6926,10)  # eval partitions
texts=[bytes(d[offs[i]:offs[i+1]]) for i in EV]
P=len(texts)
rng=random.Random(1)
def cont(b): return (b & 0xC0)==0x80
def sample(L):
    t=texts[rng.randrange(P)]
    while True:
        s=rng.randrange(len(t)-L)
        if cont(t[s]) or (s+L<len(t) and cont(t[s+L])): continue
        q=t[s:s+L]
        if b'\x00' in q: continue
        return q
def df(q): return sum(1 for t in texts if q in t)
cells={}
want=100
for L in (6,10,16):
    got={'rare':[],'medium':[],'common':[]}
    tries=0
    while min(len(v) for v in got.values())<want:
        q=sample(L); tries+=1
        c=df(q); f=c/P
        g='rare' if f<=0.01 else ('medium' if f<=0.2 else 'common')
        if len(got[g])<want: got[g].append((q,c))
    ab=[]
    while len(ab)<want:
        q=sample(L)
        if rng.random()<0.5:
            k=rng.randrange(1,L-1); r=sample(L)
            q=q[:k]+r[k:]
        else:
            k=rng.randrange(L); q=q[:k]+bytes([rng.choice(b'etaoinshrdlucmfwyp ')])+q[k+1:]
        try: q.decode()
        except: continue
        if len(q)!=L: continue
        if df(q)==0: ab.append((q,0))
    got['absent']=ab
    for g,v in got.items(): cells[(L,g)]=v
    print(L,tries,flush=True)
pickle.dump({'EV':EV,'cells':cells},open('scratch/queries.pkl','wb'))
