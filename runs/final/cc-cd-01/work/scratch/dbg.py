import sys; sys.path.insert(0,'scratch')
from common import *
import importlib.util
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.STEP=200
sh=m.train(part(i) for i in range(9423))
S=m.get_shared(sh)
import pickle; pickle.dump(sh,open('scratch/sh_dbg.pkl','wb'))
for i in range(3):
    s=m.build(part(i),sh)
    print(len(s), m.decode(s,S)[0])
