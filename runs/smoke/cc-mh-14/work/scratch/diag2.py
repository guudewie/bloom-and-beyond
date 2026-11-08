import sys, importlib, ast, numpy as np, math
sys.path.insert(0,'scratch'); from load import load
P=load(); E=np.load('scratch/E.npy')
m=importlib.import_module(sys.argv[1])
for k,v in ast.literal_eval(sys.argv[2]).items(): setattr(m,k,v)
sh=m.train(P[i] for i in E)
md=m.model(sh)
sh_,order=m._sorted_hash(md)
def H(p): p=min(max(p,1e-12),1-1e-12); return -(p*math.log2(p)+(1-p)*math.log2(1-p))
tot_rice=np.zeros((len(md.lv),md.ncls)); tot_H=np.zeros_like(tot_rice); tot_n=np.zeros_like(tot_rice); tot_m=np.zeros_like(tot_rice); tot_H0=np.zeros_like(tot_rice)
S=E[::100]
for i in S:
    present=m._present(P[i],sh_,order,md.D,sorted(md.dict_ns))
    view=present.copy()
    for li,(n,start,cnt,cls,maj,parents,_) in enumerate(md.lv):
        cand=np.ones(cnt,bool)
        for pa in parents: cand&=view[md.lv[li-1][1]+pa]
        tru=present[start:start+cnt]
        for c in range(md.ncls):
            sel=np.flatnonzero(cand&(cls==c)); seg=tru[sel]
            mino=np.flatnonzero(seg!=bool(maj[c]))
            if len(sel)==0: continue
            tot_rice[li,c]+=len(m.encode_class(mino,len(sel))) if len(mino) else 0
            tot_H[li,c]+=len(sel)*H(len(mino)/len(sel)); tot_n[li,c]+=len(sel); tot_m[li,c]+=len(mino)
np.set_printoptions(linewidth=200,precision=0,suppress=True)
print('rice bits/part\n',tot_rice/len(S)); print('H bits\n',tot_H/len(S)); print('cands\n',tot_n/len(S)); print('minority\n',tot_m/len(S))
print('total rice',tot_rice.sum()/len(S),'H',tot_H.sum()/len(S))
