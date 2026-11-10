import sys, pickle; sys.path.insert(0,'scratch')
import numpy as np
D=pickle.load(open('scratch/sim.pkl','rb')); Q=pickle.load(open('scratch/queries1.pkl','rb'))
Ui=list(range(0,1047,3)); truth=np.array([q[3][Ui] for q in Q])
allg,qid,gdf,pres,edges,cnt,vocab=[D[k] for k in 'allg qid gdf pres edges cnt vocab'.split()]
g4=np.load('scratch/df4_g.npy'); c4=np.load('scratch/df4_c.npy'); N=942
nb=len(edges)-1
gbin=np.digitize(gdf,edges)-1
p=c4/N; pp=np.clip(p,1e-6,1-1e-6); H=-(pp*np.log2(pp)+(1-pp)*np.log2(1-pp))
Hbin=np.array([H[np.digitize(p,edges)-1==b].sum() for b in range(nb)])
ncnt=cnt.mean(0)
rng=np.random.default_rng(0); u=rng.random(pres.shape)
cells={}
for i,q in enumerate(Q): cells.setdefault((q[0],q[1]),[]).append(i)
starts=np.flatnonzero(np.r_[True,qid[1:]!=qid[:-1]])
def score(eps):
    flag=(~pres)&(u>=eps[gbin][:,None])
    skip=np.zeros(truth.shape,bool); skip[qid[starts]]=np.logical_or.reduceat(flag,starts)
    assert not (skip&truth).any()
    r={c:skip[idx].sum()/(~truth[idx]).sum() for c,idx in cells.items()}
    return np.mean(list(r.values())),r
def eps_of(bits,mode):
    if mode=='k1': return np.where(bits>0,1-np.exp(-1/np.maximum(bits,1e-9)),1.0)
    if mode=='bloom': return 0.6185**bits
    if mode=='ideal': return 2.0**-bits
if __name__=='__main__':
    mode=sys.argv[1]; budget=float(sys.argv[2]) if len(sys.argv)>2 else 49500
    bits=np.zeros(nb); exact=np.zeros(nb,bool)
    def state_eps():
        e=eps_of(bits,mode); e[exact]=0; return e
    def cost(): return np.where(exact,Hbin*1.05,bits*ncnt).sum()
    cur=score(state_eps())[0]
    while True:
        best=None
        for b in range(nb):
            if exact[b]: continue
            kinds=["inc","exact"] if edges[b]>=0.05 else ["inc"]
            for kind in kinds:
                ob,oe=bits[b],exact[b]
                if kind=='inc': bits[b]+=0.25
                else: exact[b]=True
                c=cost()
                if c<=budget:
                    s=score(state_eps())[0]; gain=(s-cur)/(c-cost_now) if (c-(cost_now:=np.where(exact,Hbin*1.05,bits*ncnt).sum()))!=0 else 0
                bits[b],exact[b]=ob,oe
                if c<=budget:
                    base=cost(); g=(s-cur)/max(c-base,1)
                    if best is None or g>best[0]: best=(g,b,kind,s)
        if best is None or best[0]<=0: break
        g,b,kind,s=best
        if kind=='inc': bits[b]+=0.25
        else: exact[b]=True
        cur=s
    print('score',cur,'cost',cost())
    for b in range(nb): print(f'{edges[b]:.4f}-{edges[b+1]:.4f} n/part {ncnt[b]:.0f} H {Hbin[b]:.0f}', 'EXACT' if exact[b] else f'bits {bits[b]:.2f} eps {eps_of(bits[b:b+1],mode)[0]:.3f}')
    print({k:round(v,3) for k,v in score(state_eps())[1].items()})
