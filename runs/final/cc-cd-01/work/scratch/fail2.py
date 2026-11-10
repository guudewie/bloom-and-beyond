import sys, pickle, os; sys.path.insert(0,'scratch')
from common import *
import importlib.util, collections
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import glob
st=pickle.load(open(sys.argv[2],'rb')); sh=m.finish(*st); S=m.get_shared(sh)
ev,cells=pickle.load(open('scratch/queries.pkl','rb')); T=pickle.load(open('scratch/truth.pkl','rb'))
P=ev[:150]
sums=[m.build(part(i),sh) for i in P]
sets={n:[set(m.keys_of(part(i),n).tolist()) for i in P] for n in (4,5,6)}
for L in (6,10):
  for g in ('absent','rare','medium','common'):
    C=collections.Counter()
    for qi,q in enumerate(cells[(L,g)]):
        ks={n:m.keys_of(q,n).tolist() for n in (4,5,6)}
        for j in range(len(P)):
            if T[(L,g)][qi][j]: continue
            C['skippable']+=1
            if not m.may_contain(sums[j],q,sh): continue
            a4=all(k in sets[4][j] for k in ks[4]); a5=all(k in sets[5][j] for k in ks[5]); a6=all(k in sets[6][j] for k in ks[6])
            C['fail: some4 absent (fp)' if not a4 else 'fail: all4 present, some5 absent' if not a5 else 'fail: all5 present, some6 absent' if not a6 else 'fail: all6']+=1
    print(L,g,dict(C))
