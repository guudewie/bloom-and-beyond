import sys;sys.path.insert(0,'scratch');sys.path.insert(0,'.')
import sim,numpy as np,pickle,os
from sim import P,n
M64=np.uint64
def codes(d,N):
    b=np.frombuffer(d,np.uint8);w=len(b)-N+1;c=np.zeros(max(w,0),np.uint64)
    for j in range(N): c|=b[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def load(N):
    f='scratch/g%d.pkl'%N
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    U=[np.unique(codes(p,N)) for p in P]
    g,c=np.unique(np.concatenate(U),return_counts=True)
    pickle.dump((U,g,c),open(f,'wb'));return U,g,c
D={N:load(N) for N in (4,6)}
H=[0x9E3779B97F4A7C15,0xC2B2AE3D27D4EB4F,0x165667B19E3779F9]
def hpos(codes,N,B):
    return ((codes*M64(H[N%3]^N))>>M64(29)).astype(np.int64)%B
def run(layers,B=50000,verbose=True):
    # layers: {N: keepmask over g (bool array) }
    keep={N:D[N][1][m] for N,m in layers.items()}
    M=np.zeros((n,B),bool)
    for N,k in keep.items():
        U=D[N][0]
        for i,u in enumerate(U):
            j=np.minimum(np.searchsorted(k,u),len(k)-1);u=u[k[j]==u]
            M[i,hpos(u,N,B)]=True
    print('fill',M.mean())
    def qpos(q):
        out=[]
        for N,k in keep.items():
            if len(q)<N: continue
            c=codes(q,N);j=np.minimum(np.searchsorted(k,c),len(k)-1);c=c[k[j]==c]
            out.append(hpos(c,N,B))
        return np.concatenate(out) if out else np.array([],np.int64)
    return sim.score(M,qpos,verbose)
if __name__=="__main__":
    U4,g4,c4=D[4];U6,g6,c6=D[6]
    for hi4 in (.9,.5):
      for lo6,hi6 in ((.1,.9),(.2,.9),(.05,.5)):
        print(hi4,lo6,hi6)
        run({4:c4<hi4*n, 6:(c6>=lo6*n)&(c6<hi6*n)},verbose=False)
