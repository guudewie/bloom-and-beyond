from sim2 import *
NB=len(TH)-1
# precompute band per substring
PRE4=[]
for key,d,nsk in PRE:
    if nsk==0: continue
    dd={}
    for n,(df,ab) in d.items():
        b=np.minimum(np.searchsorted(TH,df,side='right')-1,NB-1)
        dd[n]=(df,b,ab.astype(np.float32))
    PRE4.append((key,dd,nsk))
def evaluate4(dic, R, budget_bits=49900, overhead=1.12, rib=1.06, verbose=False):
    # R: dict n -> array of r per band (len NB)
    dbits=sum(res[n]['sH'][ti(th):].sum() for n,th in dic.items())*overhead
    fbits=0
    for n,r in R.items():
        lim=ti(dic[n]) if n in dic else NB
        fbits+=(res[n]['sdf'][:lim]*r[:lim]).sum()*rib
    if dbits+fbits>budget_bits: return 0
    acc={k:[] for k in KEYS}
    for key,dd,nsk in PRE4:
        sd=None; tot=None
        for n,(df,b,ab) in dd.items():
            if n in dic:
                m_=df>=dic[n]
                if m_.any():
                    x=ab[m_].any(0); sd=x if sd is None else sd|(x>0)
            else: m_=np.zeros(len(df),bool)
            if n in R:
                w=np.where(m_,0,R[n][b])
                if w.any():
                    y=w@ab; tot=y if tot is None else tot+y
        p=np.zeros(nsk) if tot is None else 1-np.exp2(-tot)
        if sd is not None: p=np.where(sd>0,1.0,p)
        acc[key].append(p.mean())
    cells={k:np.mean(v) for k,v in acc.items()}
    sc=np.mean(list(cells.values()))
    if verbose:
        print(f'dict bits {dbits:.0f} filter bits {fbits:.0f}')
        for L in (6,10,16): print(L,' '.join(f"{g}:{cells[(L,g)]:.3f}" for g in ('absent','rare','medium','common')))
    return sc
if __name__=='__main__':
    import time
    dic={4:.5,6:.7,10:.8}
    R={4:np.ones(NB)}
    t=time.time(); print(evaluate4(dic,R,verbose=True), time.time()-t)
