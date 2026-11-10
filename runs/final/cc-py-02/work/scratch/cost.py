import sys, math, importlib.util; sys.path.insert(0,'scratch')
from common import *
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ids=list(range(0,NP,9))
shared=m.train(part(i) for i in ids)
dicts=m.parse_shared(shared)
print([ (d[0], len(d[1])) for d in dicts])
orig=m.rice_encode; cur=[]
def re(ids,out):
    before=sum(len(x) for x in out); orig(ids,out); cur.append(sum(len(x) for x in out)-before)
m.rice_encode=re
tot=[]
for i in ids[::5]:
    cur.clear(); m.build(part(i),shared); tot.append(list(cur))
tot=np.array(tot).mean(0)
k=0
for d in dicts:
    nb=len(d[3]); print(d[0], 'bits', tot[k:k+nb].sum().round(), 'bands', nb); k+=nb
