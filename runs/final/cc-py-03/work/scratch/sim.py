import numpy as np, pickle
D=pickle.load(open('sim.pkl','rb'))
NS=[n for n in D['NS'] if n in D]
EDGES=D['EDGES']; NB=len(EDGES)-1
cells=np.array(D['cells']); Q=len(cells)
contains=D['contains']; NP=contains.shape[1]
CELLS=sorted(set(cells),key=lambda c:(int(c.split('/')[0]),['absent','rare','medium','common'].index(c.split('/')[1])))
# flatten per n
F={}
for n in NS:
    qid=[];cnt=[];ab=[]
    for i,(c,a) in enumerate(D[n]['qgr']):
        qid.append(np.full(len(c),i)); cnt.append(c); ab.append(a)
    qid=np.concatenate(qid); cnt=np.concatenate(cnt); ab=np.concatenate(ab) if ab else None
    band=np.searchsorted(EDGES,cnt,side='right')-1
    F[n]=dict(qid=qid,band=band,ab=ab,hist=D[n]['hist'])
def evaluate(mode, seg_bits, verbose=False, common_cap=0.8):
    """mode[(n,b)] = None | 'x' (exact) | (seg, k).  seg_bits: dict seg->bits"""
    exact_hit=np.zeros((Q,NP),bool)
    logsurv=np.zeros((Q,NP))
    # fills
    nseg={s:np.zeros(NP) for s in seg_bits}
    for (n,b),m in mode.items():
        if m is None or m=='x' or n not in F: continue
        s,k=m; nseg[s]+=k*F[n]['hist'][:,b]
    lfill={s:np.log(np.maximum(1-np.exp(-nseg[s]/seg_bits[s]),1e-12)) for s in seg_bits}
    for n in NS:
        f=F[n]
        for b in range(NB):
            m=mode.get((n,b))
            if m is None: continue
            sel=f['band']==b
            if not sel.any(): continue
            q=f['qid'][sel]; a=f['ab'][sel]
            if m=='x':
                np.logical_or.at(exact_hit,q,a)
            else:
                s,k=m
                np.add.at(logsurv,q,a*(k*lfill[s][None,:]))
    prune=np.where(exact_hit,1.0,1-np.exp(logsurv))
    pot=~contains
    dfrac=np.array(D['df'])/1000
    res={}
    for c in CELLS:
        sel=cells==c
        if c.endswith('common'): sel&=dfrac<=common_cap
        res[c]=(prune[sel]*pot[sel]).sum()/pot[sel].sum()
    sc=np.mean(list(res.values()))
    if verbose:
        print(' '.join(f'{c}:{v:.3f}' for c,v in res.items()))
    return sc,res
