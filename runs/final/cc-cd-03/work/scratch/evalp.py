import numpy as np, pickle, time, sys, importlib.util
prog=sys.argv[1]; stride=1
over=dict(a.split('=',1) for a in sys.argv[2:])
spec=importlib.util.spec_from_file_location('m',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for k,v in over.items(): setattr(m,k,eval(v))
print(over)
offs=np.load('scratch/offs.npy'); data=open('scratch/all.bin','rb').read()
EV=list(range(0,9423,10))
t=time.time()
import os
if hasattr(m,'_collect'):
    ck='scratch/collect_%s_%s_%s.pkl'%(m.STEP,m.SPLIT_A,'-'.join('%d:%d'%kv for kv in sorted(m.CAND.items())))
    if os.path.exists(ck): cand,rows=pickle.load(open(ck,'rb'))
    else:
        cand,rows=m._collect(data[offs[i]:offs[i+1]] for i in range(0,9423,stride)); pickle.dump((cand,rows),open(ck,'wb'))
    print('collect %.1fs'%(time.time()-t)); t2=time.time()
    shared=m._pack(*m._cluster(cand,rows)); print('cluster %.1fs'%(time.time()-t2), getattr(m,'STATS',''))
elif hasattr(m,'_count'):
    ck='scratch/count_%s_%s.pkl'%(m.STEP,'-'.join(map(str,sorted(m.DICT))))
    if os.path.exists(ck): acc,seen=pickle.load(open(ck,'rb'))
    else:
        acc,seen=m._count(data[offs[i]:offs[i+1]] for i in range(0,9423,stride)); pickle.dump((acc,seen),open(ck,'wb'))
    shared=m._make_shared(acc,seen)
else: shared=m.train(data[offs[i]:offs[i+1]] for i in range(0,9423,stride)) if hasattr(m,'train') else b''
print('train %.1fs shared %d'%(time.time()-t,len(shared)))
t=time.time()
parts=[data[offs[i]:offs[i+1]] for i in EV]
sums=[m.build(b,shared) for b in parts]
bud=6250-(len(shared)+9422)//9423
print('build %.1fs/part %.3f max %d budget %d'%(time.time()-t,(time.time()-t)/len(parts),max(map(len,sums)),bud))
assert max(map(len,sums))<=bud
cells,truth=pickle.load(open(os.environ.get('QF','scratch/queries.pkl'),'rb'))
t=time.time(); res={}; bad=0; calls=0
for key,qs in cells.items():
    rs=[]
    for qi,(q,_) in enumerate(qs):
        sk=0;pot=0
        for pi,s in enumerate(sums):
            calls+=1
            ans=m.may_contain(s,q,shared)
            if truth[key][qi,pi]:
                if not ans: bad+=1
            else:
                pot+=1; sk+= (not ans)
        if pot: rs.append(sk/pot)
    res[key]=np.mean(rs)
el=time.time()-t
print('answer %.1fs  %.2fus/call  (x%.1f for full)'%(el,el/calls*1e6, 11307600/calls))
for k,v in res.items(): print(k,'%.3f'%v)
print('BAD',bad,'SCORE %.4f'%np.mean(list(res.values())))
