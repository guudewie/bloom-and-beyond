import sys, math, importlib.util; sys.path.insert(0,'scratch')
from common import *
from math import lgamma, log
spec=importlib.util.spec_from_file_location('prog','summary.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ids=list(range(0,NP,9))
shared=m.train(part(i) for i in ids)
orig=m.rice_encode; R=[0,0]
def lc(N,k): return (lgamma(N+1)-lgamma(k+1)-lgamma(N-k+1))/log(2)
cur={'N':0}
orig_enc=m.encode_exact
def re(ids,out):
    before=sum(len(x) for x in out); orig(ids,out); R[0]+=sum(len(x) for x in out)-before
m.rice_encode=re
# need N per band: patch flatnonzero usage -> approximate N from seg length via wrapper
import numpy as _np
_fz=m.np.flatnonzero
def fz(a):
    r=_fz(a); R[1]+=lc(len(a),len(r)) if a.dtype==bool else 0; return r
m.np.flatnonzero=fz
for i in ids[::10]: m.build(part(i),shared)
print('rice',R[0],'ideal(approx, includes other flatnonzero uses)',R[1])
