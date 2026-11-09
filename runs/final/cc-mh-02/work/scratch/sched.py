from model import *
import model; model.loadH(); H=model.H
import sys
EDGES=[0,1,2,4,7,14,35,70,139,208,313,348]
NBK=len(EDGES)-1
CN=[4,5,6,8]
classes=[(n,b) for n in CN for b in range(NBK)]
nC=len(classes)
bk=np.searchsorted(EDGES,np.arange(348),side='right')-1
# per partition item counts per class
Ncnt=np.zeros((pres.shape[0],nC))
for ci,(n,b) in enumerate(classes):
    k_=NS.index(n); Ncnt[:,ci]=H[:,k_][:,bk==b].sum(1)
def setup(Dcfg):
    global A, dhit, dbits, potmask, cellidx
    D={n:dict_top(n,0.2,0.9,k) for n,k in Dcfg.items() if k}
    isd=np.zeros(len(sq),bool); dbits=0
    for n,(mask,dset) in D.items():
        s=sn==n; isd[s]=np.isin(sh[s],dset); dbits+=mask.sum()
    isd&=keep
    absent=~pres; nq=len(qs)
    dhit=np.zeros((pres.shape[0],nq),bool)
    np.logical_or.at(dhit.T, sq[isd], absent[:,isd].T)
    A=np.zeros((nC,pres.shape[0],nq),np.float32)
    for ci,(n,b) in enumerate(classes):
        sel=keep&~isd&(sn==n)&(bk[np.minimum(cnt_sub,347)]==b)
        np.add.at(A[ci].T, sq[sel], absent[:,sel].T.astype(np.float32))
    potmask=~qpres
    cellidx={}
    for qi,(k_,q) in enumerate(qs): cellidx.setdefault(k_,[]).append(qi)
def score(sched, cap_bits=None, verbose=False):
    cap=((49900-dbits) if cap_bits is None else cap_bits)/1.03
    S=np.array(sched)  # levels x nC
    rows=Ncnt@S.T      # parts x levels
    ok=rows<=cap
    lvl=np.where(ok.any(1), ok.shape[1]-1-np.argmax(ok[:,::-1],1), 0)  # highest fitting level (levels monotone)
    Kp=S[lvl]  # parts x nC
    E=np.einsum('pc,cpq->pq',Kp,A)
    skip=np.where(dhit,1.0,1-0.5**E)
    sc={k_:(skip[:,qi][potmask[:,qi]].sum()/potmask[:,qi].sum()) for k_,qi in cellidx.items()}
    if verbose: print(' '.join('%s%s:%.2f'%(k_[0],k_[1][:2],v) for k_,v in sorted(sc.items())), 'mean level',lvl.mean())
    return np.mean(list(sc.values()))
if __name__=='__main__':
    setup({16:8000,10:4000,6:2000})
    sched=[np.zeros(nC)]
    cur=sched[-1].copy()
    for step in range(60):
        best=None
        for ci in range(nC):
            if cur[ci]>=6: continue
            nxt=cur.copy(); nxt[ci]+=1
            s=score(sched+[nxt])
            if best is None or s>best[0]: best=(s,ci)
        cur=cur.copy(); cur[best[1]]+=1; sched.append(cur)
        print(step,classes[best[1]],'%.4f'%best[0],flush=True)
    score(sched,verbose=True)
    np.save('scratch/sched.npy',np.array(sched))
