import numpy as np, pickle, sys, time, importlib.util, math, random
from common import *
S,out,truth=pickle.load(open('queries.pkl','rb'))
prog=sys.argv[1]
spec=importlib.util.spec_from_file_location('prog',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cache=f'/tmp/shared_{prog.replace("/","_")}.bin'
t=time.time()
if '--retrain' in sys.argv or not __import__('os').path.exists(cache):
    shared=m.train(part(i) for i in range(6926)); open(cache,'wb').write(shared)
else: shared=open(cache,'rb').read()
print('train %.1fs shared %d'%(time.time()-t,len(shared)),flush=True)
budget=6250-math.ceil(len(shared)/6926)
t=time.time()
texts=[part(i) for i in S]
sums=[m.build(x,shared) for x in texts]
bt=time.time()-t
print('build %.1fs per500 %.1fs maxsize %d budget %d'%(bt,bt/len(S)*500,max(map(len,sums)),budget),flush=True)
t=time.time(); res=[]; n=0
for key in sorted(out):
    qs=out[key]; tr=truth[key]
    sk=0; pot=0
    for qi,q in enumerate(qs):
        for pi,s in enumerate(sums):
            r=m.may_contain(s,q,shared); n+=1
            if not r:
                if tr[qi,pi]: print('UNSOUND',key,q,pi); sys.exit(1)
                sk+=1
        pot+=(~tr[qi]).sum()
    res.append(sk/pot); print(key,'%.3f'%(sk/pot))
at=time.time()-t
print('answer %.1fs  -> scaled to 8.3M checks %.1fs'%(at,at/n*8311200))
# soundness probe
rng=random.Random(5)
for k in range(300):
    pi=rng.randrange(len(S)); x=texts[pi]; L=rng.choice([1,2,3,4,5,7,8,9,11,12,13,15,17,20,24,31,32])
    p=rng.randrange(len(x)-L); q=x[p:p+L]
    if not m.may_contain(sums[pi],q,shared): print('UNSOUND probe',q); sys.exit(1)
print('SCORE %.4f'%np.mean(res))
