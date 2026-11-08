import numpy as np, sys, pickle, time, importlib.util, math, os
sys.path.insert(0,'scratch'); from load import load
P=load(); Q=pickle.load(open('scratch/queries.pkl','rb')); E=Q['E']
CELLS=[(L,c) for L in [6,10,16] for c in ['absent','rare','medium','common']]
def truth(sel,nq):
    fn=f'scratch/truth_{len(sel)}_{nq}.npy'
    if os.path.exists(fn): return np.load(fn)
    T=np.array([[[q in P[i] for i in sel] for q,_ in Q[L][c][:nq]] for L,c in CELLS])
    np.save(fn,T); return T
def run(path, npart=200, nq=200, train_step=1, seed=0, verbose=True, mod=None):
    if mod is None:
        spec=importlib.util.spec_from_file_location('m',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    else: m=mod
    t=time.time()
    shared=m.train(P[i] for i in E[::train_step]) if hasattr(m,'train') else b''
    tt=time.time()-t
    budget=6250-math.ceil(len(shared)/6926)
    rng=np.random.default_rng(seed); sel=rng.choice(E,npart,replace=False)
    T=truth(sel,nq)
    t=time.time(); sums=[m.build(P[i],shared) for i in sel]; tb=(time.time()-t)/npart*500
    mx=max(len(s) for s in sums)
    assert mx<=budget, (mx,budget)
    res={}; t=time.time(); calls=0
    for ci,(L,c) in enumerate(CELLS):
        sk=0; pot=0
        for qi,(q,_) in enumerate(Q[L][c][:nq]):
            for pi,s in enumerate(sums):
                r=m.may_contain(s,q,shared); calls+=1
                if T[ci,qi,pi]:
                    if not r: raise Exception(f'UNSOUND {q!r}')
                else:
                    pot+=1; sk+= (not r)
        res[f'{L}/{c}']=sk/max(pot,1)
    ta=(time.time()-t)/calls*8311200
    sc=np.mean(list(res.values()))
    if verbose:
        print(' '.join(f'{k}:{v:.3f}' for k,v in res.items()))
        print(f'SCORE {sc:.4f} shared={len(shared)} maxsum={mx}/{budget} train={tt:.0f}s build/500={tb:.0f}s answer_est={ta:.0f}s',flush=True)
    return sc,res
if __name__=='__main__':
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 200)
