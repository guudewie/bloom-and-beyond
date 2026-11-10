import sys,time,pickle; sys.path.insert(0,'scratch')
from common import *
import importlib.util
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.LEVELS=tuple(int(x) for x in sys.argv[3].split(','))
M.THRESH={n:float(sys.argv[4]) for n in M.LEVELS}
t=time.time(); sh=M.train(part(i) for i in range(9423)); print('train',time.time()-t)
pickle.dump(M._LAST,open(sys.argv[2],'wb'))
