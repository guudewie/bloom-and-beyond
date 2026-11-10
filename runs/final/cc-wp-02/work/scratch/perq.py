import numpy as np, pickle, sys, importlib.util, os
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
offs=np.load('scratch/offs.npy'); raw=open('scratch/all.bin','rb').read()
d=pickle.load(open('scratch/queries.pkl','rb')); T=np.load('scratch/truth.npy')
NE=100; ev=d['ev'][:NE]; T=T[:,:NE]
shared=m.select(pickle.load(open('scratch/cache_%s_tab.pkl'%os.environ['CACHE'],'rb')))
S=[m.build(raw[offs[i]:offs[i+1]],shared) for i in ev]
res={}
for qi,(L,g,q) in enumerate(d['Q']):
    r=np.array([m.may_contain(s,q,shared) for s in S]); sk=~T[qi]
    if sk.sum(): res.setdefault((L,g),[]).append(((~r&sk).sum()/sk.sum(), T[qi].mean(), q))
pickle.dump(res,open('scratch/perq.pkl','wb'))
for k,v in sorted(res.items()):
    sh=np.array([x[0] for x in v]); print(k, 'mean %.3f zero %.2f full %.2f'%(sh.mean(), (sh==0).mean(), (sh==1).mean()))
