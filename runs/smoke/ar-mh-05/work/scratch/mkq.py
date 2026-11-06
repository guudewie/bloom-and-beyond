import pickle,numpy as np
S=pickle.load(open('sample10.pkl','rb'))
rng=np.random.default_rng(1)
N=len(S)
def cut(p,L):
    while True:
        i=int(rng.integers(len(p)-L-4))
        # align to char boundary
        while p[i]&0xC0==0x80: i+=1
        q=p[i:i+L]
        try: q.decode(); 
        except UnicodeDecodeError: continue
        if b'\0' in q: continue
        return q
def df(q): return sum(q in p for p in S)
cells={}
want=60
for L in [6,10,16]:
    for g in ['absent','rare','medium','common']: cells[(L,g)]=[]
    tries=0
    while any(len(cells[(L,g)])<want for g in ['rare','medium','common']):
        q=cut(S[rng.integers(N)],L); d=df(q)/N
        g='rare' if d<=0.01 else 'medium' if d<=0.2 else 'common'
        if len(cells[(L,g)])<want: cells[(L,g)].append(q)
    while len(cells[(L,'absent')])<want:
        a=cut(S[rng.integers(N)],L); b=cut(S[rng.integers(N)],L)
        k=int(rng.integers(1,L)); q=a[:k]+b[k:]
        if len(q)!=L: continue
        try: q.decode()
        except: continue
        if df(q)==0: cells[(L,'absent')].append(q)
    print(L,flush=True)
pickle.dump(cells,open('queries.pkl','wb'))
