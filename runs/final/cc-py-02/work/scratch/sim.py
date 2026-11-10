import sys, pickle; sys.path.insert(0,'scratch')
from common import *
corpus_ids,Q,cell,T=pickle.load(open('scratch/truth.pkl','rb'))
SUB=slice(0,None,3)
pids=corpus_ids[SUB]; T=T[:,SUB]
DF={n:np.load(f'/tmp/df{n}.npz') for n in (3,4,5,6,8,12)}
def dfof(n,codes):
    g=DF[n]['g']; f=DF[n]['f']
    at=np.minimum(np.searchsorted(g,codes),len(g)-1)
    return np.where(g[at]==codes,f[at],0.0)
CONST=np.array([0x9E3779B97F4A7C15,0xC2B2AE3D27D4EB4F,0x165667B19E3779F9,0xD6E8FEB86659FD93],dtype=np.uint64)
def keyhash(n,codes):
    return (codes*np.uint64(2654435761+n*1000003))^(codes>>np.uint64(29))
def positions(h,j,m):
    return (((h*CONST[j])>>np.uint64(32))%np.uint64(m)).astype(np.int64)
texts=[parr(i) for i in pids]
cache={}
def pgrams(pi,n):
    if (pi,n) not in cache:
        c=np.unique(grams(texts[pi],n)); cache[(pi,n)]=(c,dfof(n,c))
    return cache[(pi,n)]
qcache={}
def qgrams(qi,n):
    if (qi,n) not in qcache:
        q=np.frombuffer(Q[qi],np.uint8)
        c=np.unique(grams(q,n)) if len(q)>=n else np.zeros(0,np.uint64)
        qcache[(qi,n)]=(c,dfof(n,c))
    return qcache[(qi,n)]
def run(kfun, ns=(4,), m=49900, verbose=True):
    """kfun(n, df_array) -> k array (ints). Same kfun used for partitions and queries (sound)."""
    skip=np.zeros(T.shape,bool)
    # precompute query positions
    qpos=[]
    for qi in range(len(Q)):
        lst=[]
        for n in ns:
            c,f=qgrams(qi,n); k=kfun(n,f)
            h=keyhash(n,c)
            for gi in range(len(c)):
                if k[gi]>0: lst.append([positions(h[gi:gi+1],j,m)[0] for j in range(k[gi])])
        qpos.append(lst)
    fills=[]
    for pi in range(len(pids)):
        bits=np.zeros(m,bool)
        for n in ns:
            c,f=pgrams(pi,n); k=kfun(n,f); h=keyhash(n,c)
            for j in range(k.max(initial=0)):
                sel=k>j
                bits[positions(h[sel],j,m)]=True
        fills.append(bits.mean())
        for qi in range(len(Q)):
            if T[qi,pi]: continue
            for ps in qpos[qi]:
                if not all(bits[p] for p in ps):
                    skip[qi,pi]=True; break
    res={}
    cells=sorted(set(cell)); ca=np.array([cells.index(c) for c in cell])
    for ci,c in enumerate(cells):
        sel=ca==ci
        res[c]=skip[sel].sum()/max((~T[sel]).sum(),1)
    sc=np.mean(list(res.values()))
    if verbose:
        print(' '.join(f'{c[0]}{c[1][:3]}:{v:.3f}' for c,v in res.items()), 'fill %.3f'%np.mean(fills))
    return sc
if __name__=='__main__':
    base=lambda n,f: (f<0.99).astype(int)
    print('base',run(base))
