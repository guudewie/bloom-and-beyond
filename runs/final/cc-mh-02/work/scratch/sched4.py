import sys
from model import *
import model; model.loadH(); H=model.H
Hf=np.load('scratch/hfeat.npy'); m4s=np.load('scratch/subm4.npy')
E=np.array([0,1,2,4,7,14,35,70,139,208,313,348]); NB=len(E)-1
CL=eval(sys.argv[1]); Dcfg=eval(sys.argv[2]); extra=float(sys.argv[3]) if len(sys.argv)>3 else 0
LOADF=float(sys.argv[4]) if len(sys.argv)>4 else 1.03
classes=CL; nC=len(classes)
def match(cl,n,c,m):
    cn,clo,chi,mlo,mhi=cl
    return (n==cn)&(c>=clo)&(c<chi)&(m>=mlo)&(m<mhi)
P=pres.shape[0]
Ncnt=np.zeros((P,nC))
# n=4 bins
for n in [4,5,6,8]:
    if n==4:
        lo=E[:-1]; assigned=np.full(NB,-1)
        for ci,cl in enumerate(classes):
            mm=match(cl,4,lo,lo)&(assigned<0); assigned[mm]=ci
        for b in range(NB):
            if assigned[b]>=0: Ncnt[:,assigned[b]]+=H[:,0][:, (np.arange(348)>=E[b])&(np.arange(348)<E[b+1])].sum(1)
    else:
        k=[5,6,8].index(n)
        for bc in range(NB):
            for bm in range(NB):
                for ci,cl in enumerate(classes):
                    if match(cl,n,E[bc],E[bm]): Ncnt[:,ci]+=Hf[:,k,bc,bm]; break
D={n:dict_top(n,0.2,0.9,k) for n,k in Dcfg.items() if k}
isd=np.zeros(len(sq),bool); dbits=0
for n,(mask,dset) in D.items():
    s=sn==n; isd[s]=np.isin(sh[s],dset); dbits+=mask.sum()
isd&=keep
absent=~pres; nq=len(qs)
dhit=np.zeros((P,nq),bool)
np.logical_or.at(dhit.T, sq[isd], absent[:,isd].T)
A=np.zeros((nC,P,nq),np.float32)
cs=np.minimum(cnt_sub,347)
taken=isd|~keep
for ci,cl in enumerate(classes):
    sel=~taken&match(cl,sn,cs,m4s)
    taken|=sel
    np.add.at(A[ci].T, sq[sel], absent[:,sel].T.astype(np.float32))
potmask=~qpres; cellidx={}
for qi,(k_,q) in enumerate(qs): cellidx.setdefault(k_,[]).append(qi)
def score(sched, cap_bits=None, verbose=False):
    cap=((49900-dbits-extra) if cap_bits is None else cap_bits)/LOADF
    S=np.array(sched); rows=Ncnt@S.T; ok=rows<=cap
    lvl=np.where(ok.any(1), ok.shape[1]-1-np.argmax(ok[:,::-1],1), 0)
    E_=np.einsum('pc,cpq->pq',S[lvl],A)
    skip=np.where(dhit,1.0,1-0.5**E_)
    sc={k_:(skip[:,qi][potmask[:,qi]].sum()/potmask[:,qi].sum()) for k_,qi in cellidx.items()}
    if verbose: print(' '.join('%s%s:%.2f'%(k_[0],k_[1][:2],v) for k_,v in sorted(sc.items())), 'mean level %.1f'%lvl.mean())
    return np.mean(list(sc.values()))
cur=np.zeros(nC); sched=[cur.copy()]; base=score([cur],cap_bits=1e12); cost=Ncnt.mean(0)
for step in range(60):
    best=None
    for ci in range(nC):
        if cur[ci]>=4 or cost[ci]<1: continue
        nxt=cur.copy(); nxt[ci]+=1; s=score([nxt],cap_bits=1e12); r=(s-base)/cost[ci]
        if best is None or r>best[0]: best=(r,ci,s)
    if best is None: break
    cur=cur.copy(); cur[best[1]]+=1; sched.append(cur); base=best[2]
    if (Ncnt@cur).min()>(49900-dbits)/LOADF: break
print('dbits',dbits,'FINAL %.4f'%score(sched,verbose=True))
print('order',[classes[np.flatnonzero(sched[i+1]-sched[i])[0]] for i in range(len(sched)-1)])
print('cost',dict(zip(map(str,classes),cost.astype(int))))
np.save('scratch/sched_last.npy',np.array(sched))
