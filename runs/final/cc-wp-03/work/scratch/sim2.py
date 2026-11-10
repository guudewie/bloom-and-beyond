import numpy as np, pickle, sys, time
from common import *
D,pre,suf,PRES=pickle.load(open('/tmp/simstate.pkl','rb'))
S_eval,out,truth=pickle.load(open('queries.pkl','rb'))
LV=sorted(D); NT=len(PRES)
EV=S_eval[::4]  # 175 eval partitions
def raw(buf,n):
    w=len(buf)-n+1; h=np.zeros(w,dtype=np.uint64)
    for j in range(n): h|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return h
def present(u,n):
    idx=np.searchsorted(u,D[n]); idx[idx>=len(u)]=0; return u[idx]==D[n]
if 'EPRES' not in globals():
    EPRES=[]
    for i in EV:
        b=parr(i); EPRES.append({n:present(np.unique(raw(b,n)),n) for n in LV})
# query index lists
keys=sorted(out); qidx={n:[] for n in LV}; qown={n:[] for n in LV}; qlist=[]
for key in keys:
    for q in out[key]:
        qi=len(qlist); qlist.append((key,q))
        for n in LV:
            if n>len(q): continue
            c=raw(np.frombuffer(q,np.uint8),n); ix=np.searchsorted(D[n],c); ix[ix>=len(D[n])]=0
            ok=D[n][ix]==c
            qidx[n].extend(ix[ok].tolist()); qown[n].extend([qi]*int(ok.sum()))
qidx={n:np.array(v,dtype=np.int64) for n,v in qidx.items()}; qown={n:np.array(v,dtype=np.int64) for n,v in qown.items()}
evcol=[S_eval.index(i) for i in EV]
def run(theta, maxlev=None):
    # theta: dict level->threshold
    lv=[n for n in LV if theta.get(n,0)>0]
    # train p
    flag={}; P={}
    KAs=[{} for _ in PRES]
    for n in LV:
        pc=np.zeros(len(D[n])); cc=np.zeros(len(D[n]))
        cands=[]
        for k,pr in enumerate(PRES):
            cand=np.ones(len(D[n]),bool) if n==1 else ~(KAs[k][n-1][pre[n]]|KAs[k][n-1][suf[n]])
            cands.append(cand); cc+=cand; pc+=pr[n]
        p=(pc+0.5)/(cc+1); P[n]=p
        flag[n]=p<theta.get(n,0)
        for k,pr in enumerate(PRES):
            KAs[k][n]=~cands[k] | (flag[n]&~pr[n])
    # eval
    costs=[]; skip={k:0 for k in keys}; pot={k:0 for k in keys}
    for e,pr in enumerate(EPRES):
        KA={}; cost=0
        for n in LV:
            cand=np.ones(len(D[n]),bool) if n==1 else ~(KA[n-1][pre[n]]|KA[n-1][suf[n]])
            cod=cand&flag[n]; p=np.clip(P[n],1e-4,1-1e-4)
            cost+=(-np.log2(np.where(pr[n],p,1-p))[cod]).sum()
            KA[n]=~cand|(flag[n]&~pr[n])
        costs.append(cost)
        sk=np.zeros(len(qlist),bool)
        for n in LV:
            if len(qidx[n]): sk[qown[n][KA[n][qidx[n]]]]=True
        for qi,(key,q) in enumerate(qlist):
            tr=truth[key][out[key].index(q),evcol[e]]
            if not tr:
                pot[key]+=1; skip[key]+=sk[qi]
            elif sk[qi]: print('BUG',key,q)
    res={k:skip[k]/pot[k] for k in keys}
    print(theta,'cost mean %.0f max %.0f'%(np.mean(costs),np.max(costs)),'SCORE %.3f'%np.mean(list(res.values())),' '.join('%d%s:%.2f'%(k[0],k[1][0],v) for k,v in res.items()),flush=True)
    return P,flag
if __name__=='__main__':
    for th in [dict(zip(LV,[1,1,1,0,0,0])),dict(zip(LV,[1,1,0.5,0.2,0.05,0])),dict(zip(LV,[1,1,0.3,0.1,0.03,0.01])),dict(zip(LV,[1,1,0.7,0.3,0.1,0.03])),dict(zip(LV,[1,1,0.2,0.05,0.01,0.003]))]:
        run(th)
