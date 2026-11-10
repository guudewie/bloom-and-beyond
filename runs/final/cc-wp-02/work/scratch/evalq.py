import numpy as np, pickle, sys, time, importlib.util, math, random
prog=sys.argv[1]; NE=int(sys.argv[2]) if len(sys.argv)>2 else 300; TSTEP=int(sys.argv[3]) if len(sys.argv)>3 else 1
spec=importlib.util.spec_from_file_location('m',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
offs=np.load('scratch/offs.npy'); raw=open('scratch/all.bin','rb').read()
d=pickle.load(open('scratch/queries.pkl','rb')); T=np.load('scratch/truth.npy')
ev=d['ev'][:NE]; T=T[:,:NE]
t0=time.time()
import os
if hasattr(m,'finalize') and os.environ.get('CACHE'):
    cf='scratch/cache_'+os.environ['CACHE']+'.pkl'
    if os.path.exists(cf): stats=pickle.load(open(cf,'rb'))
    else:
        cap={}
        orig=m.finalize; m.finalize=lambda st: cap.setdefault('s',st)
        m.train(raw[offs[i]:offs[i+1]] for i in range(0,6926,TSTEP)); m.finalize=orig
        stats=cap['s']; pickle.dump(stats,open(cf,'wb'),protocol=4)
    if hasattr(m,'tables'):
        tf=cf.replace('.pkl','_tab.pkl')
        if os.path.exists(tf): tab=pickle.load(open(tf,'rb'))
        else: tab=m.tables(stats); pickle.dump(tab,open(tf,'wb'),protocol=4)
        shared=m.select(tab)
    else: shared=m.finalize(stats)
else:
    shared=m.train(raw[offs[i]:offs[i+1]] for i in range(0,6926,TSTEP)) if hasattr(m,'train') else b''
t1=time.time()
S=[m.build(raw[offs[i]:offs[i+1]],shared) for i in ev]
t2=time.time()
budget=6250-math.ceil(len(shared)/6926)
print('train %.1fs build %.3fs/part shared %d budget %d maxsum %d'%(t1-t0,(t2-t1)/NE,len(shared),budget,max(map(len,S))))
cells={}; viol=0; t3=time.process_time()
for qi,(L,g,q) in enumerate(d['Q']):
    r=np.array([m.may_contain(s,q,shared) for s in S])
    viol+=int((T[qi]&~r).sum())
    sk=~T[qi]
    if sk.sum()>0: cells.setdefault((L,g),[]).append((~r&sk).sum()/sk.sum())
t4=time.process_time()
print('answer %.2f us/call  -> est full %.0fs'%((t4-t3)/len(d['Q'])/NE*1e6,(t4-t3)/len(d['Q'])/NE*8311200))
tot=[]
for L in (6,10,16):
    row=[]
    for g in ('absent','rare','medium','common'):
        v=np.mean(cells[(L,g)]); tot.append(v); row.append('%s %.3f'%(g,v))
    print(L,' '.join(row))
print('VIOLATIONS',viol,'SCORE %.4f'%np.mean(tot))
