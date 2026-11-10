import sys,time,pickle; sys.path.insert(0,'scratch')
from common import *
import importlib.util
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
sh=open(sys.argv[2],'rb').read()
Q=pickle.load(open('scratch/queries1.pkl','rb'))
U=list(range(0,9423,9))[::6]
S=[M.build(part(i),sh) for i in U]
t=time.time(); M.may_contain(S[0],b'abcdef',sh); print('shared parse',time.time()-t)
t=time.time()
for s in S: M.may_contain(s,b'abcdef',sh)
print('decode per part ms',(time.time()-t)/len(S)*1e3)
t=time.time(); n=0
for q in Q:
    for s in S: M.may_contain(s,q[2],sh); n+=1
print('per call us',(time.time()-t)/n*1e6)
