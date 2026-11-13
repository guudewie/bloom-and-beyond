# local end-to-end harness: python scratch/harness.py prog.py [--shared cache.bin] [--every 35]
import sys, importlib.util, numpy as np, pickle, time, os, math
sys.path.insert(0,'scratch')
import argparse
ap=argparse.ArgumentParser(); ap.add_argument('prog'); ap.add_argument('--shared'); ap.add_argument('--nq',type=int,default=0)
a=ap.parse_args()
spec=importlib.util.spec_from_file_location('prog',a.prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
offs=np.load('scratch/offs.npy'); mm=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r'); NP=len(offs)-1
def parts():
    for k in range(NP): yield bytes(mm[offs[k]:offs[k+1]])
t0=time.time()
if a.shared and os.path.exists(a.shared): shared=open(a.shared,'rb').read()
else:
    shared=m.train(parts())
    if a.shared: open(a.shared,'wb').write(shared)
print('train %.1fs shared %d bytes charge %d'%(time.time()-t0,len(shared),math.ceil(len(shared)/NP)))
budget=6250-math.ceil(len(shared)/NP)
from lab import qall,cellid,TS2,S2,score,show,NQ
t0=time.time(); sums=[m.build(bytes(mm[offs[k]:offs[k+1]]),shared) for k in S2]
mx=max(len(s) for s in sums); print('build %.2fs/part, max summary %d budget %d %s'%((time.time()-t0)/len(S2),mx,budget,'OVER' if mx>budget else 'ok'))
qi=np.where(cellid>=0)[0]
if a.nq: qi=qi[::max(1,len(qi)//a.nq)]
det=np.zeros((NQ,len(S2)),dtype=bool)
t0=time.time()
for pi,s in enumerate(sums):
    for q in qi: det[q,pi]=not m.may_contain(s,qall[q],shared)
dt=time.time()-t0; n=len(qi)*len(sums)
print('answer %.2f us/call -> est %.0fs for 8.3M'%(dt/n*1e6,dt/n*8311200))
bad=(det&TS2).sum(); print('VIOLATIONS',bad)
# extra soundness probes: random substrings len 1..32 from partitions themselves
rng=np.random.default_rng(5); v=0
for pi,k in enumerate(S2[:60]):
    t=bytes(mm[offs[k]:offs[k+1]])
    for _ in range(300):
        L=int(rng.integers(1,33)); p=int(rng.integers(0,len(t)-L)); q=t[p:p+L]
        if not m.may_contain(sums[pi],q,shared): v+=1
    for q in (t[:5],t[-7:],t[:1],t[-1:],t[-33:][:32],t[:16]):
        if q and not m.may_contain(sums[pi],q,shared): v+=1
print('PROBE VIOLATIONS',v)
mask=np.zeros(NQ,dtype=bool); mask[qi]=True
show(score(det,TS2,mask),a.prog)
