import numpy as np, sys, importlib.util, pickle, math, time, os
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
offs=np.load('scratch/offs.npy'); raw=open('scratch/all.bin','rb').read()
tab=pickle.load(open('scratch/cache_%s_tab.pkl'%os.environ['CACHE'],'rb')); shared=m.select(tab)
budget=6250-math.ceil(len(shared)/6926)
t=time.time(); worst=0; mx=0
for i in range(6926):
    s=m.build(raw[offs[i]:offs[i+1]],shared); mx=max(mx,len(s))
    dm,bs,bz=m._decode(s,shared)
    if i%500==0: print(i,time.time()-t,flush=True)
    worst=max(worst,-bz)
print('maxlen',mx,'budget',budget,'min bloom bits',-worst,'time',time.time()-t)
