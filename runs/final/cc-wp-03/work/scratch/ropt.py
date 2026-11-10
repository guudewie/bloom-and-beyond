exec(open('xorm.py').read().split("cur={4:")[0])
import time
cur={4:[(0,0.003,1,2),(0.003,0.5,1,1)],3:[(0,0.003,1,1)],6:[(0.35,0.7,1,1)]}
s,k=M1.cfg(band_spec(mk(cur)))
def f(s,k): return np.mean([xscore(M_,s,k,ovh=1.053)[0] for M_ in (M1,M2)])
best=f(s,k); print('start',best,flush=True)
G=M1.G
for it in range(4):
    imp=False; t=time.time()
    for g in np.random.RandomState(it).permutation(G):
        for sv,kv in [(0,1),(0.5,1),(1,1),(1,2),(0.25,1)]:
            if sv==s[g] and (kv==k[g] or sv==0): continue
            ts=s.copy(); tk=k.copy(); ts[g]=sv; tk[g]=kv; v=f(ts,tk)
            if v>best+2e-4: best=v; s=ts; k=tk; imp=True; print(' ',M1.LV[g//10],g%10,sv,kv,round(v,4),flush=True)
    print(it,round(best,4),'%.0fs'%(time.time()-t),flush=True)
    if not imp: break
for li,n in enumerate(M1.LV): print(n,'s',s[li*10:(li+1)*10],'k',k[li*10:(li+1)*10])
pickle.dump((s,k),open('/tmp/ropt.pkl','wb'))
