from sim import *
import sys, math
BC=pickle.load(open('bandcnt.pkl','rb'))
BYTES_PER_LISTED=float(sys.argv[1]) if len(sys.argv)>1 else 3.5
pmid=np.array([(EDGES[b]+EDGES[b+1]-1)/2/1000 for b in range(NB)])
def H(p): p=np.clip(p,1e-9,1-1e-9); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
def full(cfg):
    # cfg[n] = dict(L=band, low=mode, modes={b:mode for b>=L})
    mode={}; listed=0; xbits=0
    for n,c in cfg.items():
        for b in range(NB):
            m=c['low'] if b<c['L'] else c['modes'].get(b,c['low'])
            mode[(n,b)]=m
            if b>=c['L'] and m!=c['low']: listed+=BC[n][b]
            if m=='x': xbits+=BC[n][b]*H(pmid[b])*1.08
    budget=(6250-math.ceil(listed*BYTES_PER_LISTED/9423))*8-xbits
    return mode,budget,listed
def score(cfg,verbose=False):
    mode,budget,listed=full(cfg)
    if budget<1000: return -1,None
    return evaluate(mode,{0:budget},verbose)[0],(budget,listed)
cfg={4:dict(L=4,low=(0,1),modes={13:None})}
best,info=score(cfg,True); print(best,info)
opts=[None,(0,1),(0,2),'x']
for it in range(3):
    improved=False
    for n in NS:
        c=cfg.get(n,dict(L=4,low=None,modes={}))
        cands=[]
        for o in [None,(0,1),(0,2),(0,3)]:
            if o!=c['low']: cands.append(dict(c,low=o))
        for L in range(3,NB):
            if L!=c['L']: cands.append(dict(c,L=L))
        for b in range(c['L'],NB):
            for o in opts:
                if o!=c['modes'].get(b,c['low']):
                    mm=dict(c['modes']); mm[b]=o; cands.append(dict(c,modes=mm))
        for cc in cands:
            t=dict(cfg); t[n]=cc
            s,info=score(t)
            if s>best+1e-4:
                best=s; cfg=t; c=cc; improved=True
                print(it,n,cc,round(best,4),info,flush=True)
    if not improved: break
print(cfg)
print(score(cfg,True))
pickle.dump(cfg,open('cfg_s3.pkl','wb'))
