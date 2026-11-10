import sys; sys.path.insert(0,'scratch')
from common import *
import importlib.util
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
for T in [0.05,0.1,0.2,0.4]:
    M.T=T
    sh=M.train(part(i) for i in range(0,9423,20))
    ex=[int.from_bytes(M.build(part(i),sh)[:4],'little') for i in range(0,9423,300)]
    n=M.parse_shared(sh)[0]
    print(T,'vocab',n,'exact bytes mean',np.mean(ex),'max',max(ex))
