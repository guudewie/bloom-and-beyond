import sys, pickle, time, importlib.util, math, random; sys.path.insert(0,'scratch')
from common import *
prog=sys.argv[1]
spec=importlib.util.spec_from_file_location('prog',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
corpus_ids,Q,cell,T=pickle.load(open('scratch/truth.pkl','rb'))
t=time.time()
shared=m.train(part(i) for i in corpus_ids)
print('train',time.time()-t,'shared',len(shared))
budget=6250-math.ceil(len(shared)/9423)
t=time.time(); sums=[]
for i in corpus_ids:
    s=m.build(part(i),shared); assert len(s)<=budget,(len(s),budget); sums.append(s)
print('build/part',(time.time()-t)/len(corpus_ids))
t=time.time()
R=np.zeros(T.shape,bool)
for qi,q in enumerate(Q):
    for j,s in enumerate(sums):
        R[qi,j]=m.may_contain(s,q,shared)
dt=time.time()-t
assert not (T&~R).any(), 'UNSOUND'
cells=sorted(set(cell)); ca=np.array([cells.index(c) for c in cell]); tot=[]
for ci,c in enumerate(cells):
    sel=ca==ci; v=(~R[sel]&~T[sel]).sum()/max((~T[sel]).sum(),1); tot.append(v); print(c,round(v,4))
print('answer us/check',dt/R.size*1e6)
# probe
random.seed(5); bad=0
for _ in range(3000):
    j=random.randrange(len(corpus_ids)); tx=part(corpus_ids[j]); L=random.randint(1,32); p=random.randrange(len(tx)-L)
    q=tx[p:p+L]
    if not m.may_contain(sums[j],q,shared): bad+=1
print('probe unsound',bad)
print('SCORE',np.mean(tot))
