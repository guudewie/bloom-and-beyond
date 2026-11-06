import sys;sys.path.insert(0,'scratch');sys.path.insert(0,'.')
import sim,numpy as np,summary
from sim import P,n
U=[np.unique(summary.codes_of(p)) for p in P]
g,c=np.unique(np.concatenate(U),return_counts=True)
df=c/n
M64=np.uint64
CENTER=0.5
def run(T0,vlo,vhi,V,bloomfrac_bits=50000-0,verbose=False):
    stop=g[df>=T0]
    # vocab: grams with df in [vlo,vhi) pick V closest to median? take highest df below vhi
    cand=np.where((df>=vlo)&(df<min(vhi,T0)))[0]
    cand=cand[np.argsort(np.abs(np.log(df[cand]/CENTER)),kind="stable")][:V]
    vocab=np.sort(g[cand])
    nb=50000-len(vocab)
    def pos(codes):
        # returns positions array and mask; stop dropped
        out=np.full(len(codes),-1,np.int64)
        i=np.searchsorted(vocab,codes);i=np.minimum(i,max(len(vocab)-1,0))
        isv=(vocab[i]==codes) if len(vocab) else np.zeros(len(codes),bool)
        out[isv]=i[isv]
        iss=np.searchsorted(stop,codes);iss=np.minimum(iss,len(stop)-1);iss=stop[iss]==codes
        rest=~isv&~iss
        out[rest]=len(vocab)+((codes[rest]*M64(0x9E3779B97F4A7C15))>>M64(32)).astype(np.int64)%nb
        return out
    M=np.zeros((n,50000),bool)
    for k,u in enumerate(U):
        p=pos(u);M[k,p[p>=0]]=True
    def qpos(q):
        cs=summary.codes_of(q);p=pos(cs);return p[p>=0]
    return sim.score(M,qpos,verbose)
if __name__=="__main__":
    run(.9,0,1,0,verbose=True)
    for V in (10000,20000,30000):
      for T0 in (.9,.99):
        print(V,T0);run(T0,.0,1,V)
