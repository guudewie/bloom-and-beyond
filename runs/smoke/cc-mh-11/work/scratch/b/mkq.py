import pickle,random
random.seed(1)
E=pickle.load(open('scratch/b/eval_s.pkl','rb'))
N=len(E)
def df(q): return sum(q in t for t in E)
Q={}
for L in (6,10,16):
    cells={'absent':[],'rare':[],'medium':[],'common':[]}
    tries=0
    while min(len(v) for v in cells.values())<40 and tries<4000:
        tries+=1
        t=random.choice(E); i=random.randrange(len(t)-L)
        q=t[i:i+L]
        if random.random()<0.4:
            # splice for absent
            t2=random.choice(E); j=random.randrange(len(t2)-L); h=random.randrange(1,L)
            q=q[:h]+t2[j+h:j+L]
        try: q.decode()
        except: continue
        if b'\x00' in q: continue
        d=df(q)/N
        c='absent' if d==0 else 'rare' if d<=.01 else 'medium' if d<=.2 else 'common'
        if len(cells[c])<40: cells[c].append(q)
    print(L,{k:len(v) for k,v in cells.items()})
    Q[L]=cells
pickle.dump(Q,open('scratch/b/q.pkl','wb'))
