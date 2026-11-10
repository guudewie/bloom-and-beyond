import numpy as np, random, pickle, time
offs=np.load('scratch/offs.npy'); data=open('scratch/all.bin','rb').read()
EV=list(range(0,9423,10))
parts=[data[offs[i]:offs[i+1]] for i in EV]
rng=random.Random(7)
def sample(L, pool):
    while True:
        p=rng.choice(pool); b=data[offs[p]:offs[p+1]]
        s=rng.randrange(0,len(b)-L)
        q=b[s:s+L]
        try: q.decode()
        except: continue
        if b'\0' in q: continue
        return q
def df(q): return sum(1 for b in parts if q in b)
n=len(parts)
cells={}
want=100
t=time.time()
others=[i for i in range(9423) if i%10!=0]
for L in (6,10,16):
    got={'absent':[], 'rare':[], 'medium':[], 'common':[]}
    tries=0; seen=set()
    while min(len(v) for k,v in got.items() if k!='absent')<want and tries<200000:
        tries+=1
        q=sample(L,EV); d=df(q)/n
        g='rare' if d<=0.01 else 'medium' if d<=0.2 else 'common'
        lo={'rare':d,'medium':0.01,'common':0.2}[g]
        if rng.random()>lo/max(d,1e-9): continue
        if len(got[g])<want and q not in seen: got[g].append((q,d)); seen.add(q)
    while len(got['absent'])<want:
        q=sample(L,others)
        if q not in seen and df(q)==0: got['absent'].append((q,0)); seen.add(q)
    for k,v in got.items(): cells[(L,k)]=v; print(L,k,len(v),tries,time.time()-t)
truth={k:np.array([[q in b for b in parts] for q,_ in v]) for k,v in cells.items()}
pickle.dump((cells,truth),open('scratch/queriesU.pkl','wb'))
