from sim import *
import sys, math, random
BC=pickle.load(open('bandcnt.pkl','rb'))
BYTES_PER_LISTED=3.4
pmid=np.array([(EDGES[b]+EDGES[b+1]-1)/2/1000 for b in range(NB)])
def xcost(N,p):
    q=min(p,1-p); k=max(q*N,1)
    r=max(0,int(math.floor(math.log2(N/k)))) if N>k else 0
    ef=k*r+k+N/2**r+1
    return min(N,ef)+16
def full(cfg):
    mode={}; listed=0; xbits=0
    for n,c in cfg.items():
        for b in range(NB):
            m=c['low'] if b<c['L'] else c['modes'].get(b,c['low'])
            mode[(n,b)]=m
            if b>=c['L'] and m!=c['low']: listed+=BC[n][b]
            if m=='x': xbits+=xcost(BC[n][b],pmid[b])
    budget=(6250-math.ceil(listed*BYTES_PER_LISTED/9423))*8-xbits
    return mode,budget,listed
def score(cfg,verbose=False):
    mode,budget,listed=full(cfg)
    if budget<1000: return -1,None
    return evaluate(mode,{0:budget},verbose)[0],(int(budget),int(listed))
if __name__=='__main__':
    import os
    cfg=pickle.load(open(sys.argv[2],"rb")) if len(sys.argv)>2 else {4: {"L": 4, "low": (0, 1), "modes": {13: None, 8: "x", 9: "x", 10:"x"}}, 5: {"L": 4, "low": None, "modes": {9: "x", 11: "x"}}, 8: {"L": 4, "low": None, "modes": {9: "x", 10: "x"}}, 12: {"L": 4, "low": None, "modes": {10: "x", 11: "x", 12: "x"}}}
    best,info=score(cfg,True); print(best,info)
    opts=[None,(0,1),(0,2),'x']
    random.seed(int(sys.argv[1]) if len(sys.argv)>1 else 0)
    for it in range(4000):
        n=random.choice(NS)
        c=cfg.get(n,dict(L=4,low=None,modes={}))
        r=random.random()
        if r<0.1: cc=dict(c,low=random.choice([None,(0,1),(0,2)]))
        elif r<0.2: cc=dict(c,L=random.randint(4,NB-1))
        else:
            mm=dict(c['modes'])
            for _ in range(random.choice([1,1,2])):
                b=random.randint(c['L'],NB-1); mm[b]=random.choice(opts)
            cc=dict(c,modes=mm)
        t=dict(cfg); t[n]=cc
        s,inf=score(t)
        if s>best+1e-5:
            best=s; cfg=t
            print(it,n,cc,round(best,4),inf,flush=True)
            pickle.dump(cfg,open(f'cfg_s4_{sys.argv[1]}.pkl','wb'))
    print(cfg); print(score(cfg,True))
