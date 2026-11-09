from sim2 import *
def evaluate3(dic, bloom, budget_bits=49900, overhead=1.12, verbose=False, kmax=4, fmul=1.0):
    # bloom: {n: upper df cap}
    dbits=sum(res[n]['sH'][ti(th):].sum() for n,th in dic.items())*overhead
    items=0
    for n,u in bloom.items():
        hi=min(u, dic.get(n,9))
        items+=res[n]['sdf'][:ti(hi)].sum() if hi<=1 else res[n]['sdf'].sum()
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
            if n in bloom:
                mb=df<min(bloom[n],dic.get(n,9))
                if mb.any():
                    y=ab[mb].sum(0); a=y if a is None else a+y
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
    THS=[float(t) for t in TH[1:-1]]
    best=({4:.5,6:.7,10:.8},{4:1.0}); bs=evaluate3(*best)
    improved=True
    while improved:
        improved=False
        dic,bl=best
        cands=[]
        for n in range(3,17):
            for th in THS+[None]:
                d=dict(dic)
                if th is None: d.pop(n,None)
                else: d[n]=th
                cands.append((d,bl))
                b=dict(bl)
                if th is None: b.pop(n,None)
                else: b[n]=th
                if b: cands.append((dic,b))
            b=dict(bl); b[n]=1.0; cands.append((dic,b))
        for c in cands:
            s=evaluate3(*c)
            if s>bs+1e-5: bs,best,improved=s,c,True
        print(round(bs,4),best,flush=True)
    evaluate3(*best,verbose=True)
