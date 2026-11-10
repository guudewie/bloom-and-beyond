import sys,pickle; sys.path.insert(0,'scratch')
from common import *
ev,cells=pickle.load(open('scratch/queries.pkl','rb')); T=pickle.load(open('scratch/truth.pkl','rb'))
def codes(b,n):
    buf=np.frombuffer(b,dtype=np.uint8); w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
NS=(3,4,5,6,8)
sets={n:[np.unique(codes(part(i),n)) for i in ev[:400]] for n in NS}
def absent_any(q,n,j):
    c=codes(q,n)
    if len(c)==0: return False
    u=sets[n][j]; at=np.minimum(np.searchsorted(u,c),len(u)-1)
    return bool((u[at]!=c).any())
for combo in [(3,),(4,),(5,),(6,),(8,),(4,8),(4,6,8),(3,4,5,6,8)]:
    out=[]
    for k,qs in cells.items():
        sk=tot=0
        for qi,q in enumerate(qs):
            for j in range(400):
                if T[k][qi][j]: continue
                tot+=1
                if any(absent_any(q,n,j) for n in combo): sk+=1
        out.append(sk/tot)
    print(combo, round(np.mean(out),4), ' '.join(f'{x:.3f}' for x in out),flush=True)
