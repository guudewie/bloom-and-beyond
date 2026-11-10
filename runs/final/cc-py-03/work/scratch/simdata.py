from common import *
import numpy as np, pickle
from mkq import E
NS=(3,4,5,6,7,8,10,12,16)
EDGES=np.array([0,1,2,4,11,31,101,201,401,601,801,901,951,991,1001])  # band b: EDGES[b]<=c<EDGES[b+1]
NB=len(EDGES)-1
qs=pickle.load(open('qraw.pkl','rb'))
rng=np.random.default_rng(1)
def cellname(n,d):
    f=d/1000
    return f'{n}/'+('absent' if d==0 else 'rare' if f<=0.01 else 'medium' if f<=0.2 else 'common')
by={}
for x in qs: by.setdefault(cellname(x[0],x[2]),[]).append(x)
sel=[]
for k,v in sorted(by.items()):
    v=list({x[1]:x for x in v}.values())
    rng.shuffle(v); sel+= [(k,)+x for x in v[:250]]
print({k:min(250,len(set(x[1] for x in v))) for k,v in by.items()})
SUB=E[:300]
def g(buf,n): return grams(buf,n) if n<=8 else hgrams(buf,n)
out={'cells':[s[0] for s in sel],'q':[s[2] for s in sel],'df':[s[3] for s in sel],'NS':NS,'EDGES':EDGES}
texts=[np.frombuffer(part(i),np.uint8) for i in E]
subidx=[list(E).index(i) for i in SUB]
contains=np.array([[s[2] in texts[j].tobytes() for j in subidx] for s in sel])
out['contains']=contains
for n in NS:
    us=[np.unique(g(t,n)) for t in texts]
    G,C=np.unique(np.concatenate(us),return_counts=True)
    hist=np.zeros((len(SUB),NB),np.int64)
    for k,j in enumerate(subidx):
        c=C[np.searchsorted(G,us[j])]
        hist[k]=np.histogram(c,bins=EDGES)[0]
    qgr=[]
    for s in sel:
        b=np.frombuffer(s[2],np.uint8)
        qg=np.unique(g(b,n)) if len(b)>=n else np.zeros(0,np.uint64)
        idx=np.searchsorted(G,qg); idx[idx>=len(G)]=0
        cnt=np.where(G[idx]==qg,C[idx],0)
        absent=np.zeros((len(qg),len(SUB)),bool)
        for k,j in enumerate(subidx):
            u=us[j]; ii=np.searchsorted(u,qg); ii[ii>=len(u)]=0
            absent[:,k]= u[ii]!=qg
        qgr.append((cnt,absent))
    out[n]={'hist':hist,'qgr':qgr}
    print(n,len(G),hist.sum(1).mean(),flush=True)
    del us,G,C
pickle.dump(out,open('sim.pkl','wb'))
