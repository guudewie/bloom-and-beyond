import numpy as np, pickle, sys, time, importlib.util, math
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
import os
Q=pickle.load(open(os.environ.get('QF','scratch/queries2.pkl'),'rb')); EV=Q['EV']; cells=Q['cells']
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
t0=time.time()
cache=sys.argv[2] if len(sys.argv)>2 else None
shared=b''
if hasattr(m,'train'):
    shared=m.train(bytes(d[offs[i]:offs[i+1]]) for i in range(6926))
print('train %.1fs shared %d'%(time.time()-t0,len(shared)),flush=True)
budget=6250-math.ceil(len(shared)/6926)
t0=time.time()
texts=[bytes(d[offs[i]:offs[i+1]]) for i in EV]
sums=[m.build(t,shared) for t in texts]
bt=time.time()-t0
print('build %.1fs (%.3f/part) max %d budget %d'%(bt,bt/len(texts),max(map(len,sums)),budget),flush=True)
assert max(map(len,sums))<=budget
tot=[];viol=0;at=0
for key,qs in sorted(cells.items()):
    pot=0;sk=0
    for q,_ in qs:
        pres=[q in t for t in texts]
        t1=time.process_time()
        ans=[m.may_contain(s,q,shared) for s in sums]
        at+=time.process_time()-t1
        for p,a in zip(pres,ans):
            if p and not a: viol+=1
            if not p: pot+=1; sk+= (not a)
    r=sk/max(pot,1); tot.append(r)
    print(key,'%.3f'%r)
# probe: short/odd queries
import random; rng=random.Random(5)
for _ in range(300):
    t=texts[rng.randrange(len(texts))]; L=rng.randrange(1,33); s=rng.randrange(len(t)-L); q=t[s:s+L]
    for j,tt in enumerate(texts[:60]):
        if q in tt and not m.may_contain(sums[j],q,shared): viol+=1
print('SCORE %.4f viol %d answer cpu %.1fs (x%.1f for full)'%(np.mean(tot),viol,at,6926/len(texts)))
