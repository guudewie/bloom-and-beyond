import sys
from model import *
import model; model.loadH(); H=model.H
CL=eval(sys.argv[1]); Dcfg=eval(sys.argv[2]); extra=float(sys.argv[3]) if len(sys.argv)>3 else 0
classes=CL; nC=len(classes)
Ncnt=np.zeros((pres.shape[0],nC)); cidx=np.full(len(sq),-1)
for ci,(n,lo,hi) in enumerate(classes):
    k_=NS.index(n); Ncnt[:,ci]=H[:,k_][:,lo:hi].sum(1)
D={n:dict_top(n,0.2,0.9,k) for n,k in Dcfg.items() if k}
isd=np.zeros(len(sq),bool); dbits=0
for n,(mask,dset) in D.items():
    s=sn==n; isd[s]=np.isin(sh[s],dset); dbits+=mask.sum()
isd&=keep
absent=~pres; nq=len(qs)
dhit=np.zeros((pres.shape[0],nq),bool)
np.logical_or.at(dhit.T, sq[isd], absent[:,isd].T)
A=np.zeros((nC,pres.shape[0],nq),np.float32)
cs=np.minimum(cnt_sub,347)
for ci,(n,lo,hi) in enumerate(classes):
    sel=keep&~isd&(sn==n)&(cs>=lo)&(cs<hi)
    np.add.at(A[ci].T, sq[sel], absent[:,sel].T.astype(np.float32))
potmask=~qpres; cellidx={}
for qi,(k_,q) in enumerate(qs): cellidx.setdefault(k_,[]).append(qi)
def score(sched, cap_bits=None, verbose=False):
    cap=((49900-dbits-extra) if cap_bits is None else cap_bits)/1.03
    S=np.array(sched); rows=Ncnt@S.T; ok=rows<=cap
    lvl=np.where(ok.any(1), ok.shape[1]-1-np.argmax(ok[:,::-1],1), 0)
    E=np.einsum('pc,cpq->pq',S[lvl],A)
    skip=np.where(dhit,1.0,1-0.5**E)
    sc={k_:(skip[:,qi][potmask[:,qi]].sum()/potmask[:,qi].sum()) for k_,qi in cellidx.items()}
    if verbose: print(' '.join('%s%s:%.2f'%(k_[0],k_[1][:2],v) for k_,v in sorted(sc.items())), 'mean level %.1f'%lvl.mean())
    return np.mean(list(sc.values()))
cur=np.zeros(nC); sched=[cur.copy()]; base=score([cur],cap_bits=1e12); cost=Ncnt.mean(0)
capped=[]
for step in range(40):
    best=None
    for ci in range(nC):
        if cur[ci]>=4 or cost[ci]<1: continue
        nxt=cur.copy(); nxt[ci]+=1; s=score([nxt],cap_bits=1e12); r=(s-base)/cost[ci]
        if best is None or r>best[0]: best=(r,ci,s)
    if best is None: break
    cur=cur.copy(); cur[best[1]]+=1; sched.append(cur); base=best[2]
    capped.append(score(sched))
    if (Ncnt@cur).min()>(49900-dbits)/1.03: break
print('dbits',dbits,'FINAL %.4f'%score(sched,verbose=True))
print([classes[np.flatnonzero(sched[i+1]-sched[i])[0]] for i in range(len(sched)-1)])
np.save('scratch/sched_last.npy',np.array(sched))
