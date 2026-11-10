import sys,pickle,importlib.util,numpy as np
from common import *
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
for kv in sys.argv[2:]:
    k,v=kv.split('='); setattr(M,k,eval(v))
SH=M.train(part(i) for i in range(0,9423,4))
S=M.unpack_shared(SH)
print('shared',len(SH),'ng',S['ng'],'blocks',S['blocks'], {n:len(f[0]) for n,f in S['fams'].items()})
sz=[]
for i in range(3,9423,300):
    s=M.build(part(i),SH); r=M._decode_summary(s,S); bstart=r[1]; sz.append(bstart)
print('section bytes mean',np.mean(sz),'max',np.max(sz))
