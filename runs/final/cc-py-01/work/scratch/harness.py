import sys, pickle, time, importlib.util, math; sys.path.insert(0,'scratch')
from common import *
prog=sys.argv[1]; trainstep=int(sys.argv[2]) if len(sys.argv)>2 else 10
spec=importlib.util.spec_from_file_location('prog',prog); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
Q=pickle.load(open('scratch/queries1.pkl','rb'))
U=list(range(0,9423,9))[::3]; Ui=list(range(0,1047,3))
truth=np.array([q[3][Ui] for q in Q])
t=time.time()
import os
if os.environ.get('SHARED'): shared=open(os.environ['SHARED'],'rb').read()
else: shared=M.train(part(i) for i in range(0,9423,trainstep)) if hasattr(M,'train') else b''
print('train',time.time()-t,'shared',len(shared))
budget=6250-math.ceil(len(shared)/9423)
t=time.time(); S=[M.build(part(i),shared) for i in U]; bt=time.time()-t
print('build per part',bt/len(U),'max size',max(map(len,S)),'budget',budget)
assert max(map(len,S))<=budget
t=time.time()
pred=np.array([[M.may_contain(s,q[2],shared) for s in S] for q in Q])
at=time.time()-t; print('answer per call us',at/pred.size*1e6, 'projected',at/pred.size*9423*1200)
bad=(truth&~pred).sum(); print('VIOLATIONS',bad)
cells=sorted(set((q[0],q[1]) for q in Q),key=lambda c:(c[0],['absent','rare','medium','common'].index(c[1])))
res={}
for c in cells:
    idx=[i for i,q in enumerate(Q) if (q[0],q[1])==c]
    w=np.ones(len(idx))
    res[c]=(w*(~pred[idx]).sum(1)).sum()/(w*(~truth[idx]).sum(1)).sum()
print(' '.join(f'{c[0]}{c[1][:3]}:{v:.3f}' for c,v in res.items()), 'MEAN %.4f'%np.mean(list(res.values())))
# extra soundness probes: random substrings 1-32 bytes
import random; rng=random.Random(5); bad=0
for j,i in enumerate(U[:40]):
    p=part(i)
    for _ in range(60):
        L=rng.randint(1,32); s=rng.randrange(len(p)-L); q=p[s:s+L]
        try: q.decode()
        except: continue
        if not M.may_contain(S[j],q,shared): bad+=1
print('probe violations',bad)
