import sys;sys.path.insert(0,'scratch');sys.path.insert(0,'.')
import d3
from d3 import *
for N in (5,8,10):
    if N not in D: D[N]=load(N)
def run3(lay,T0=.99,B=50000,verbose=False):
    # lay: dict N->V ; N=4 gets Bloom for the rest
    voc={};off=0;pos_off={}
    for N,V in lay.items():
        U,g,c=D[N]
        cm=np.where(c>=T0*n,-1,c) if N==4 else c
        voc[N]=np.sort(g[np.argsort(-cm,kind='stable')[:V]]);pos_off[N]=off;off+=V
    U4,g4,c4=D[4];stop=g4[c4>=T0*n];nb=B-off
    def pos(N,u):
        out=np.full(len(u),-1,np.int64)
        v=voc.get(N)
        if v is not None and len(v):
            i=np.minimum(np.searchsorted(v,u),len(v)-1);isv=v[i]==u;out[isv]=pos_off[N]+i[isv]
        else: isv=np.zeros(len(u),bool)
        if N==4:
            j=np.minimum(np.searchsorted(stop,u),len(stop)-1);iss=stop[j]==u
            r=~isv&~iss
            out[r]=off+((u[r]*M64(H[0]))>>M64(32)).astype(np.int64)%nb
        return out
    M=np.zeros((n,B),bool)
    for N in set(lay)|{4}:
        for k in range(n):
            p=pos(N,D[N][0][k]);M[k,p[p>=0]]=True
    def qpos(q):
        out=[pos(N,codes(q,N)) for N in set(lay)|{4} if len(q)>=N]
        p=np.concatenate(out);return p[p>=0]
    return sim.score(M,qpos,verbose)
if __name__=="__main__":
    for lay in ({4:20000,6:10000},{4:20000,6:5000,8:5000},{4:20000,5:5000,6:5000},{4:20000,6:6000,10:4000}):
        print(lay);run3(lay,verbose=True)
