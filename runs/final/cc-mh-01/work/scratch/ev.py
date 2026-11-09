import pickle, sys, time, importlib.util, random, math
import numpy as np
from load import partitions
S=pickle.load(open('sample.pkl','rb'))
Q=pickle.load(open('queries.pkl','rb'))
T=pickle.load(open('truth.pkl','rb'))
def load_mod(path):
    spec=importlib.util.spec_from_file_location('m',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def probes(n=400,seed=7):
    r=random.Random(seed); out=[]
    for _ in range(n):
        t=r.choice(S); L=r.randint(1,32); i=r.randrange(len(t)-L); q=t[i:i+L]
        try: q.decode()
        except: continue
        out.append(q)
    return out
def run(path, step=5, nq=150):
    m=load_mod(path)
    t=time.time()
    if hasattr(m,'train'):
        shared=m.train(partitions())
    else: shared=b''
    tt=time.time()-t
    budget=6250-math.ceil(len(shared)/6926)
    t=time.time(); sums=[m.build(p,shared) for p in S]; tb=time.time()-t
    assert max(map(len,sums))<=budget, (max(map(len,sums)),budget)
    t=time.time(); res={}; bad=0; calls=0
    for (L,g),qs in Q.items():
        rs=[]
        for q,tr in zip(qs[:nq],T[(L,g)]):
            pot=0; rej=0
            for inn,s in zip(tr,sums):
                r=m.may_contain(s,q,shared); calls+=1
                if inn:
                    if not r: bad+=1
                else:
                    pot+=1; rej+= (not r)
            if pot: rs.append(rej/pot)
        res[(L,g)]=np.mean(rs)
    ta=time.time()-t
    for q in probes():
        for p,s in zip(S,sums):
            if q in p and not m.may_contain(s,q,shared): bad+=1
    print(f'{path}: shared={len(shared)} train={tt:.1f}s build={tb/len(S)*500:.1f}s/500 answer={ta/calls*8311200:.1f}s(est) BAD={bad}')
    for L in (6,10,16): print('  ',L,' '.join(f'{g}={res[(L,g)]:.3f}' for g in ('absent','rare','medium','common')))
    print('  SCORE',np.mean(list(res.values())))
if __name__=='__main__':
    for p in sys.argv[1:]: run(p)
    import resource; print('  MAXRSS MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
