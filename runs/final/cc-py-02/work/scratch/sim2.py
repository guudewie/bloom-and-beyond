from sim import *
def rice_cost(ids, N):
    # cost to code sorted ids (subset of range N) with best Rice param, plus 5-bit header
    k=len(ids)
    if k==0: return 5+16
    gaps=np.diff(np.concatenate([[-1],ids]))-1
    best=1e18
    for r in range(0,16):
        c=k*(r+1)+(gaps>>r).sum()
        best=min(best,c)
    return best+5+16
def bandsplit(f, edges):
    return np.searchsorted(edges,f,side='right')
def run2(exact, bloom, total=49900, edges=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99), verbose=True):
    """exact: {n: T} grams with df>=T stored exactly. bloom: {n:(lo,hi)} grams with lo<=df<hi in bloom (k=1)."""
    edges=np.array(edges)
    # dictionary ids: per n, grams with df>=T, sorted by df -> id per band
    dicts={}
    for n,Tn in exact.items():
        g=DF[n]['g']; f=DF[n]['f']; sel=f>=Tn
        dicts[n]=(g[sel], f[sel])
    skip=np.zeros(T.shape,bool); costs=[]; fills=[]
    # per-query structures
    qinfo=[]
    for qi in range(len(Q)):
        ex=[]; bl=[]
        for n in set(exact)|set(bloom):
            c,f=qgrams(qi,n)
            if n in exact:
                m_=f>=exact[n]; ex.append((n,c[m_])); 
            else: m_=np.zeros(len(c),bool)
            if n in bloom:
                lo,hi=bloom[n]; s=(~m_)&(f>=lo)&(f<hi); bl.append(keyhash(n,c[s]))
        qinfo.append((ex, np.concatenate(bl) if bl else np.zeros(0,np.uint64)))
    for pi in range(len(pids)):
        cost=0; psets={}
        for n,(dg,dfv) in dicts.items():
            c,f=pgrams(pi,n)
            pres=np.isin(dg,c)
            psets[n]=set(c.tolist())
            b=bandsplit(dfv,edges)
            for bi in np.unique(b):
                sel=b==bi; pr=pres[sel]; mean_f=dfv[sel].mean()
                ids=np.nonzero(~pr if mean_f>=0.5 else pr)[0]
                cost+=rice_cost(ids,sel.sum())
        m=int(total-cost); costs.append(cost)
        bits=np.zeros(m,bool)
        for n,(lo,hi) in bloom.items():
            c,f=pgrams(pi,n)
            s=(f>=lo)&(f<hi)
            if n in exact: s&=f<exact[n]
            bits[positions(keyhash(n,c[s]),0,m)]=True
        fills.append(bits.mean())
        for qi in range(len(Q)):
            if T[qi,pi]: continue
            ex,bl=qinfo[qi]
            hit=False
            for n,cs in ex:
                S=psets[n]
                for x in cs.tolist():
                    if x not in S: hit=True; break
                if hit: break
            if not hit and len(bl):
                if not bits[positions(bl,0,m)].all(): hit=True
            skip[qi,pi]=hit
    res={}
    cells=sorted(set(cell)); ca=np.array([cells.index(c) for c in cell])
    for ci,c in enumerate(cells):
        sel=ca==ci
        res[c]=skip[sel].sum()/max((~T[sel]).sum(),1)
    sc=np.mean(list(res.values()))
    if verbose:
        print(' '.join(f'{c[0]}{c[1][:3]}:{v:.3f}' for c,v in res.items()), 'fill %.3f exactcost %.0f'%(np.mean(fills),np.mean(costs)))
    return sc
if __name__=='__main__':
    import ast
    for spec in sys.argv[1:]:
        ex,bl=ast.literal_eval(spec)
        print(spec, run2(ex,bl), flush=True)
