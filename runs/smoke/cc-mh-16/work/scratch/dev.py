# dev: train on the sample directly, save shared, print diagnostics
import sys, time, importlib.util, numpy as np, json
prog=sys.argv[1]; out=sys.argv[2]; over=json.loads(sys.argv[3]) if len(sys.argv)>3 else {}
spec=importlib.util.spec_from_file_location('prog',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
offs=np.load('scratch/offs.npy'); mm=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
texts=[bytes(mm[offs[k]:offs[k+1]]) for k in range(0,6926,m.STEP)]
P=dict(m.PARAMS); 
for k,v in over.items(): P[k]={int(a):b for a,b in v.items()} if isinstance(v,dict) else v
dbg={}; t0=time.time(); sh=m._train(texts,P,dbg); print('train %.1fs shared %d (%d B/part)'%(time.time()-t0,len(sh),-(-len(sh)//6926)))
open(out,'wb').write(sh)
kf=dbg['kf']; fl=dbg['flevel']; p=dbg['p']
print('greedy %.1fs ninc %d'%(time.time()-dbg['t_greedy0'],dbg['ninc'])); print('rounds',len(dbg['log']),'spent %.0f budget %.0f'%(dbg['spent'],dbg['budget']),dbg['tailk']); print(dbg['kclass']); print(np.round(dbg['ccost']).clip(0,99999)); print('est %.4f'%dbg['est'].mean(),np.round(dbg['est'],2))
for n in m.LEVELS:
    s=fl==n; print(n,'cands',s.sum(),'bm',(kf[s]<0).sum(),'k1',(kf[s]==1).sum(),'k2',(kf[s]==2).sum(),'k3',(kf[s]==3).sum(),'bloomload %.0f'%(p[s]*np.maximum(kf[s],0)).sum())
b=p[kf<0]; H=-(b*np.log2(b)+(1-b)*np.log2(1-b))
print('bm n %d sumH %.0f'%(len(b),H.sum()), 'hist', np.histogram(b,[0,.2,.25,.3,.4,.5,.6,.7,.8,.9,1])[0])
np.save('scratch/bm_p.npy',b)
