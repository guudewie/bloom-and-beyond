import numpy as np, sys, pickle, time
sys.path.insert(0,'scratch'); from load import load
P=load(); N=len(P)
rng=np.random.default_rng(1)
idx=rng.permutation(N); Qset=idx[:500]; E=np.sort(idx[500:])
EP=[P[i] for i in E]; QP=[P[i] for i in Qset]; NE=len(EP)
samp=[EP[i] for i in rng.choice(NE,300,replace=False)]
def df_exact(q): return sum(1 for p in EP if q in p)
def df_samp(q): return sum(1 for p in samp if q in p)/len(samp)
def cand(src,L):
    while True:
        p=src[rng.integers(len(src))]
        s=int(rng.integers(0,len(p)-L))
        while s>0 and (p[s]&0xC0)==0x80: s-=1
        q=p[s:s+L]
        if len(q)==L and (s+L>=len(p) or (p[s+L]&0xC0)!=0x80) and b'\x00' not in q: return q
out={'E':E,'Q':Qset}
t0=time.time()
for L in [6,10,16]:
    c={'absent':[],'rare':[],'medium':[],'common':[]}
    tries=0
    while min(len(v) for v in c.values())<100:
        tries+=1
        q=cand(EP,L); f=df_samp(q)
        if f>0.25:
            if len(c['common'])<100: c['common'].append((q,int(f*NE)))
        elif f<=0.0 and len(c['rare'])<100:
            d=df_exact(q)
            if d<=0.01*NE: c['rare'].append((q,d))
        elif 0.0<f<0.25 and len(c['medium'])<100:
            d=df_exact(q)
            if 0.01*NE<d<=0.2*NE: c['medium'].append((q,d))
            elif d>0.2*NE and len(c['common'])<100: c['common'].append((q,d))
        if len(c['absent'])<100:
            q=cand(QP,L)
            if df_samp(q)==0 and df_exact(q)==0: c['absent'].append((q,0))
        if tries%200==0: print(L,{k:len(v) for k,v in c.items()},tries,time.time()-t0,flush=True)
    print(L,{k:len(v) for k,v in c.items()},tries,time.time()-t0,flush=True)
    out[L]=c
pickle.dump(out,open('scratch/queries.pkl','wb'))
