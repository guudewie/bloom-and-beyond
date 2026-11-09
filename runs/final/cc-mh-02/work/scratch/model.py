import numpy as np, pickle
Z=np.load('scratch/pres.npz'); pres=Z['pres']; qpres=Z['qpres']; sq=Z['sub_q']; sn=Z['sub_n']; df=Z['df']; occ=Z['occ']; sh=Z['sub_h']
qs=pickle.load(open('scratch/qs.pkl','rb'))
NS=[4,5,6,8,10,12,16]
H=None
def loadH():
    global H; H=np.load('scratch/hist.npy')
L=347
# dedupe subgrams within a query (same n & hash)
key=sq.astype(np.uint64)*np.uint64(1000003)+sh
_,first=np.unique(np.stack([sq,sn,sh.view(np.int64)],1),axis=0,return_index=True)
keep=np.zeros(len(sq),bool); keep[first]=True
cnt_sub=np.round(df*L).astype(int)
def evaluate(dict_rule, bloom_rule, total_bits=49900, verbose=True, kmax=8):
    """dict_rule(n, c)->bool array; bloom_rule(n,c)->bool array (c=sample count 0..347)"""
    c=np.arange(348)
    dbits=0; items=np.zeros(pres.shape[0])
    for k,n in enumerate(NS):
        dbits+=dict_rule(n,ST[n][0],ST[n][1]).sum()
        bm=bloom_rule(n,c)&~dict_rule(n,c,None)
        items+=H[:,k][:,bm].sum(1)
    m=total_bits-dbits
    ks=np.arange(1,kmax+1)[None,:]
    f=((1-np.exp(-ks*items[:,None]/max(m,1)))**ks).min(1) if m>0 else np.ones(len(items))
    isd=np.zeros(len(sq),bool); isb=np.zeros(len(sq),bool)
    for n in NS:
        s=sn==n
        isd[s]=dict_rule(n,cnt_sub[s],occ[s]); isb[s]=bloom_rule(n,cnt_sub[s])&~isd[s]
    isd&=keep; isb&=keep
    absent=~pres
    nq=len(qs)
    dhit=np.zeros((pres.shape[0],nq),bool); nb=np.zeros((pres.shape[0],nq))
    np.logical_or.at(dhit.T, sq[isd], absent[:,isd].T)
    np.add.at(nb.T, sq[isb], absent[:,isb].T.astype(float))
    skip=np.where(dhit,1.0,1-f[:,None]**nb)
    res={}
    for qi,(k_,q) in enumerate(qs):
        res.setdefault(k_,[0,0]); pot=~qpres[:,qi]
        res[k_][0]+=skip[pot,qi].sum(); res[k_][1]+=pot.sum()
    sc={k_:a/b for k_,(a,b) in res.items()}
    if verbose:
        print('dictbits %d  mean f %.3f  items %.0f'%(dbits,f.mean(),items.mean()))
        print(' '.join('%s%s:%.2f'%(k_[0],k_[1][:2],v) for k_,v in sorted(sc.items())))
    print('SCORE %.4f'%np.mean(list(sc.values())))
    return np.mean(list(sc.values()))
ST={}
for n in NS:
    z=np.load(f'scratch/st{n}.npz'); ST[n]=(z['c'],z['o'])

def prep():
    global absT, cs, qmask
    absT=(~pres).T  # sub x part
def evaluate2(dsel, kfun, total_bits=49900, verbose=False, ret_cells=False):
    """dsel: n -> (bool mask over ST[n] entries) for dict; kfun(n, c)->int k array for bloom (0=skip)."""
    c=np.arange(348)
    dbits=0; load=np.zeros(pres.shape[0])
    isd=np.zeros(len(sq),bool); kk=np.zeros(len(sq))
    for k_,n in enumerate(NS):
        s=sn==n
        if n in dsel:
            dmask,dset=dsel[n]; dbits+=dmask.sum()
            isd[s]=np.isin(sh[s],dset)
        kc=kfun(n,c)
        load+=(H[:,k_]*kc[None,:]).sum(1)
        kk[s]=np.where(isd[s],0,kc[cnt_sub[s]])
    # NOTE: dict grams assumed not in bloom (approx: load includes them if kfun says so)
    m=total_bits-dbits
    fill=1-np.exp(-load/m)
    isd&=keep; kk*=keep
    absent=~pres; nq=len(qs)
    dhit=np.zeros((pres.shape[0],nq),bool); nb=np.zeros((pres.shape[0],nq))
    np.logical_or.at(dhit.T, sq[isd], absent[:,isd].T)
    sel=kk>0
    np.add.at(nb.T, sq[sel], (absent[:,sel]*kk[sel]).T)
    skip=np.where(dhit,1.0,1-fill[:,None]**nb)
    res={}
    for qi,(k_,q) in enumerate(qs):
        res.setdefault(k_,[0,0]); pot=~qpres[:,qi]
        res[k_][0]+=skip[pot,qi].sum(); res[k_][1]+=pot.sum()
    sc={k_:a/b for k_,(a,b) in res.items()}
    if verbose:
        print('dictbits %d  mean fill %.3f'%(dbits,fill.mean()))
        print(' '.join('%s%s:%.2f'%(k_[0],k_[1][:2],v) for k_,v in sorted(sc.items())))
    return np.mean(list(sc.values()))
def dict_top(n,lo,hi,K,alpha=1.0):
    z=np.load(f'scratch/st{n}.npz'); c=z['c']; o=z['o'].astype(float); g=z['g']
    m=(c>=lo*L)&(c<hi*L); v=np.where(m,o**alpha*(1-c/L),-1)
    idx=np.argsort(-v)[:K]; idx=idx[v[idx]>0]
    mask=np.zeros(len(c),bool); mask[idx]=True
    return mask, np.sort(g[idx])
