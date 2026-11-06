import pickle,numpy as np,sys
sys.path.insert(0,'.')
import summary
P=pickle.load(open('scratch/p5.pkl','rb'))
n=len(P)
rng=np.random.default_rng(1)
def mkqueries(per=100):
    Q={}
    sets={}
    allp=P
    out=[]
    for L in (6,10,16):
        got={'absent':[],'rare':[],'medium':[],'common':[]}
        tries=0
        while min(len(v) for v in got.values())<per and tries<200000:
            tries+=1
            p=P[rng.integers(n)];i=rng.integers(len(p)-L)
            q=p[i:i+L]
            if b'\x00' in q: continue
            try: q.decode()
            except: continue
            if tries%3==0:
                b=bytearray(q);b[rng.integers(L)]=rng.choice(list(b'abcdefghijklmnopqrstuvwxyz '));q=bytes(b)
            cnt=np.array([q in x for x in P]); c=cnt.mean()
            g='absent' if c==0 else 'rare' if c<=.01 else 'medium' if c<=.2 else 'common'
            if len(got[g])<per: got[g].append((q,cnt))
        for g,v in got.items(): out+= [(L,g,q,c) for q,c in v]
    return out
import os
if os.path.exists('scratch/q.pkl'): Q=pickle.load(open('scratch/q.pkl','rb'))
else:
    Q=mkqueries(); pickle.dump(Q,open('scratch/q.pkl','wb'))
def score(M,qpos,verbose=True):
    # M: n x bits bool matrix; qpos(q)-> list of position arrays (each must be set)
    cells={}
    for L,g,q,cnt in Q:
        pos=qpos(q)
        keep=np.ones(n,bool)
        if len(pos): keep=M[:,pos].all(axis=1)
        assert not (cnt&~keep).any(),"UNSOUND"
        can=(~cnt).sum()
        if can==0: continue
        cells.setdefault((L,g),[]).append(((~keep).sum())/can)
    r={k:np.mean(v) for k,v in cells.items()}
    if verbose:
        for g in ('absent','rare','medium','common'): print(g,' '.join('%.3f'%r.get((L,g),0) for L in (6,10,16)))
    s=np.mean(list(r.values()));print('score %.4f'%s);return s
