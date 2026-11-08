import numpy as np, sys
sys.path.insert(0,'scratch'); from load import load; import v2
P=load(); S=P[::10]; N=len(S)
def H(f): f=np.clip(f,1e-12,1-1e-12); return -(f*np.log2(f)+(1-f)*np.log2(1-f))
t4,t6=float(sys.argv[1]),float(sys.argv[2]); L2=int(sys.argv[3]) if len(sys.argv)>3 else 6
u4=[np.unique(v2.hashes(b,4)) for b in S]
g4,c4=np.unique(np.concatenate(u4),return_counts=True); d4=g4[c4>=t4*N]
u6=[];
for b in S:
    h,ix=np.unique(v2.hashes(b,L2),return_index=True); u6.append((h,ix,b))
g6,c6=np.unique(np.concatenate([x[0] for x in u6]),return_counts=True); keep=c6>=t6*N; d6=g6[keep]; f6=c6[keep]/N
print('dict4',len(d4),'dict6',len(d6),'H4',H(c4[c4>=t4*N]/N).sum(),'H6',H(f6).sum())
# parents of each d6 gram: need strings. get from first occurrence
par={}
for h,ix,b in u6:
    m=np.isin(h,d6)
    for hh,i in zip(h[m],ix[m]):
        if hh not in par: par[int(hh)]=b[i:i+L2]
d6l=d6.tolist()
P4=np.array([[ v2.py_hash(par[g][j:j+4],4) for j in range(L2-3)] for g in d6l],dtype=np.uint64)
# per partition: candidates = all sub4 present
cand_cnt=np.zeros(len(d6)); pres_cnt=np.zeros(len(d6)); ncand=[]
for (h4),(h6,_,_) in zip(u4,u6):
    cand=np.isin(P4,h4).all(1); pres=np.isin(d6,h6)
    assert not (pres & ~cand).any()
    cand_cnt+=cand; pres_cnt+=pres; ncand.append(cand.sum())
pc=pres_cnt/np.maximum(cand_cnt,1)
Hc=(cand_cnt*H(pc)).sum()/N
print('mean candidates',np.mean(ncand),'cond H',Hc)
