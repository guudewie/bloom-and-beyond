import numpy as np, pickle, random
offs=np.load('scratch/offs.npy'); data=open('scratch/all.bin','rb').read()
EV=list(range(0,9423,10)); parts=[data[offs[i]:offs[i+1]] for i in EV]
acc,seen=pickle.load(open('scratch/count_3_4-5-6-7-8-10.pkl','rb'))
g,c=acc[6]; d=c/seen
rng=np.random.default_rng(5)
cells={}
for name,lo,hi in (('common',0.2,1.01),('medium',0.01,0.2)):
    idx=np.flatnonzero((d>lo*0.8)&(d<=hi*1.2)); rng.shuffle(idx)
    got=[]
    for k in idx:
        q=int(g[k]).to_bytes(6,'little')
        try: q.decode()
        except: continue
        if b'\0' in q: continue
        df=sum(1 for b in parts if q in b)/len(parts)
        if lo<df<=hi if name=='medium' else df>lo:
            got.append((q,df))
        if len(got)==100: break
    cells[(6,name+'U')]=got; print(name,[q for q,_ in got[:30]])
truth={k:np.array([[q in b for b in parts] for q,_ in v]) for k,v in cells.items()}
pickle.dump((cells,truth),open('scratch/queries6u.pkl','wb'))
