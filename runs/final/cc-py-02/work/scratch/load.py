import sys, math, importlib.util; sys.path.insert(0,'scratch')
from common import *
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ids=list(range(0,NP,9))
shared=m.train(part(i) for i in ids)
budget=6250-math.ceil(len(shared)/9423)
orig=m.build_filter; stats=[]
def bf(keys,room):
    r=orig(keys,room); stats.append((len(keys),room,r[0]&3, r[0]>>2)); return r
m.build_filter=bf
for i in ids[::5]: m.build(part(i),shared)
a=np.array(stats)
print('keys',np.percentile(a[:,0],[0,10,50,90,100]))
print('room',np.percentile(a[:,1],[0,10,50,90,100]))
print('bits/key',np.percentile(a[:,1]*8/np.maximum(a[:,0],1),[0,10,50,90,100]))
print('ncols',np.bincount(a[:,2]), 'seeds>0',(a[:,3]>0).sum())
