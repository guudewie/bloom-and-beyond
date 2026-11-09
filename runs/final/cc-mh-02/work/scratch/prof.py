import sys, time, pickle, importlib.util, numpy as np
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
import os
if os.path.exists('scratch/shared_v4.bin'): shared=open('scratch/shared_v4.bin','rb').read()
else:
    shared=m.train(bytes(d[offs[i]:offs[i+1]]) for i in range(6926)); open('scratch/shared_v4.bin','wb').write(shared)
Q=pickle.load(open('scratch/queries.pkl','rb'))
qs=[q for v in Q['cells'].values() for q,_ in v]
sums=[m.build(bytes(d[offs[i]:offs[i+1]]),shared) for i in range(0,6926,140)]
print('seeds used',[s[1] for s in sums], 'levels',[s[0] for s in sums])
t=time.process_time()
for q in qs:
    for s in sums[:1]: m.may_contain(s,q,shared)
print('setup per query+first call %.3f ms'%((time.process_time()-t)/len(qs)*1000))
t=time.process_time(); n=0
for q in qs:
    for s in sums: m.may_contain(s,q,shared); n+=1
print('per call %.2f us'%((time.process_time()-t)/n*1e6))
t=time.process_time(); n=0
for q in qs:
    for s in sums: m.may_contain(s,q,shared); n+=1
print('steady per call %.2f us'%((time.process_time()-t)/n*1e6))
import cProfile
cProfile.run('[m.may_contain(s,q,shared) for q in qs for s in sums]',sort='tottime')
