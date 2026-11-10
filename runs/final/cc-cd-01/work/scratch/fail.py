import sys, pickle; sys.path.insert(0,'scratch')
from common import *
import importlib.util, collections
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sh=pickle.load(open(sys.argv[2],'rb')); S=m.get_shared(sh)
ev,cells=pickle.load(open('scratch/queries.pkl','rb')); T=pickle.load(open('scratch/truth.pkl','rb'))
P=ev[:150]
sums=[m.build(part(i),sh) for i in P]
sets4=[set(m.keys_of(part(i),4).tolist()) for i in P]
sets5=[set(m.keys_of(part(i),5).tolist()) for i in P]
for L in (6,10):
  for g in ('absent','rare','medium'):
    C=collections.Counter()
    for qi,q in enumerate(cells[(L,g)]):
        k4=m.keys_of(q,4).tolist(); k5=m.keys_of(q,5).tolist()
        for j in range(len(P)):
            if T[(L,g)][qi][j] or not m.may_contain(sums[j],q,sh): continue
            all4=all(k in sets4[j] for k in k4); all5=all(k in sets5[j] for k in k5)
            C['all4 present' if all4 else 'some4 absent (bloom fp)']+=1
            C['all5 present' if all5 else 'some5 absent']+=1
    print(L,g,dict(C))
