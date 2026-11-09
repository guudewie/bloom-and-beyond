import numpy as np, pickle
from common import hcodes
ev=pickle.load(open('ev.pkl','rb')); Q,truth=pickle.load(open('queries.pkl','rb'))
N=len(ev)
TH=np.array([0.0,0.01,0.02,0.03,0.05,0.07,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.98,1.0001])
res={}
for n in range(3,17):
    subs=sorted({q[i:i+n] for qs in Q.values() for q in qs for i in range(len(q)-n+1)})
    sh=np.array([hcodes(s,n)[0] for s in subs],np.uint64); o=np.argsort(sh); shs=sh[o]
    pres=np.zeros((len(subs),N),bool)
    sets=[]
    for j,t in enumerate(ev):
        u=np.unique(hcodes(t,n)); sets.append(u)
        pres[o,j]=np.isin(shs,u)
    g,c=np.unique(np.concatenate(sets),return_counts=True); del sets
    df=c/N
    # per-gram: count of grams in df bins, and sum of df (expected per-part presence)
    bi=np.searchsorted(TH,df,side='right')-1
    cnt=np.bincount(bi,minlength=len(TH)); sdf=np.bincount(bi,weights=df,minlength=len(TH))
    q=np.clip(df,1e-9,1-1e-9); H=-(q*np.log2(q)+(1-q)*np.log2(1-q))
    sH=np.bincount(bi,weights=H,minlength=len(TH))
    res[n]=dict(subs={s:i for i,s in enumerate(subs)},pres=pres,cnt=cnt,sdf=sdf,sH=sH)
    print(n,len(subs),cnt[:6],sdf.round(0)[:8],flush=True)
pickle.dump((TH,res),open('anal.pkl','wb'))
