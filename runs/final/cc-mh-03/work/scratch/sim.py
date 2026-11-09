import numpy as np, pickle, math, itertools
TH,res=pickle.load(open('anal.pkl','rb')); Q,truth=pickle.load(open('queries.pkl','rb'))
N=693
def ti(th): return int(np.searchsorted(TH,th-1e-9))
def evaluate(dic, bloom, budget_bits=49900, overhead=1.12, verbose=False, kmax=4):
    dbits=sum(res[n]['sH'][ti(th):].sum() for n,th in dic.items())*overhead
    items=sum(res[n]['sdf'][:ti(dic[n])].sum() if n in dic else res[n]['sdf'].sum() for n in bloom)
    m=budget_bits-dbits
    if m<=1000: return None
    f=min((1-math.exp(-k*items/m))**k for k in range(1,kmax+1))
    cells={}
    for key,qs in Q.items():
        rs=[]
        for q,tr in zip(qs,truth[key]):
            skip_d=np.zeros(N,bool); a=np.zeros(N)
            for n in set(dic)|set(bloom):
                r=res[n]
                for i in range(len(q)-n+1):
                    s=q[i:i+n]; idx=r['subs'][s]; pr=r['pres'][idx]; df=pr.mean()
                    if n in dic and df>=dic[n]: skip_d|=~pr
                    elif n in bloom: a+=~pr
            p=np.where(skip_d,1.0,1-f**a)
            sk=~tr
            if sk.sum(): rs.append(p[sk].mean())
        cells[key]=np.mean(rs)
    sc=np.mean(list(cells.values()))
    if verbose:
        print(f'dict bits {dbits:.0f} bloom items {items:.0f} m {m:.0f} f {f:.3f}')
        for L in (6,10,16): print(L,' '.join(f"{g}:{cells[(L,g)]:.3f}" for g in ('absent','rare','medium','common')))
    return sc
if __name__=='__main__':
    print(evaluate({4:0.9},[4],verbose=True))
