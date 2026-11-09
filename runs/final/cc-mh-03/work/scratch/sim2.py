import numpy as np, pickle, math, time
TH,res=pickle.load(open('anal.pkl','rb')); Q,truth=pickle.load(open('queries.pkl','rb'))
N=693
KEYS=list(Q.keys())
# per query: per n: (df array, absent matrix)
PRE=[]
for key in KEYS:
    for q,tr in zip(Q[key],truth[key]):
        d={}
        for n in range(3,min(16,len(q))+1):
            r=res[n]; idx=[r['subs'][q[i:i+n]] for i in range(len(q)-n+1)]
            pr=r['pres'][idx]; d[n]=(pr.mean(1), ~pr[:, ~tr])
        PRE.append((key,d,(~tr).sum()))
def ti(th): return int(np.searchsorted(TH,th-1e-9))
def evaluate(dic, bloom, budget_bits=49900, overhead=1.12, verbose=False, kmax=4, mult=1.0):
    dbits=sum(res[n]['sH'][ti(th):].sum() for n,th in dic.items())*overhead
    items=sum(res[n]['sdf'][:ti(dic[n])].sum() if n in dic else res[n]['sdf'].sum() for n in bloom)*mult
    m=budget_bits-dbits
    if m<=1000: return 0
    f=min((1-math.exp(-k*items/m))**k for k in range(1,kmax+1))
    lf=math.log(max(f,1e-300))
    acc={k:[] for k in KEYS}
    for key,d,nsk in PRE:
        if nsk==0: continue
        sd=None; a=None
        for n,(df,ab) in d.items():
            if n in dic:
                m_=df>=dic[n]
                if m_.any():
                    x=ab[m_].any(0); sd=x if sd is None else sd|x
                if n in bloom and (~m_).any():
                    y=ab[~m_].sum(0); a=y if a is None else a+y
            elif n in bloom:
                y=ab.sum(0); a=y if a is None else a+y
        p=np.zeros(nsk) if a is None else 1-np.exp(lf*a)
        if sd is not None: p=np.where(sd,1.0,p)
        acc[key].append(p.mean())
    cells={k:np.mean(v) for k,v in acc.items()}
    sc=np.mean(list(cells.values()))
    if verbose:
        print(f'dict bits {dbits:.0f} bloom items {items:.0f} m {m:.0f} f {f:.3f}')
        for L in (6,10,16): print(L,' '.join(f"{g}:{cells[(L,g)]:.3f}" for g in ('absent','rare','medium','common')))
    return sc
if __name__=='__main__':
    t=time.time(); print(evaluate({4:0.9},[4],verbose=True)); print(time.time()-t)
