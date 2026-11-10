import sys, pickle; sys.path.insert(0,'scratch')
from common import *
import importlib.util
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sh=m.train(part(i) for i in range(9423))
pickle.dump(sh,open(sys.argv[2],'wb'))
S=m.get_shared(sh)
fills=[];mbs=[];nbk=[]
for i in range(3,9423,400):
    s=m.build(part(i),sh); mb=int.from_bytes(s[:2],'little')
    b=np.unpackbits(np.frombuffer(s[2:2+mb],np.uint8)); fills.append(b.mean()); mbs.append(mb)
    nbk.append(len(m.present_of(part(i),S,True)[1]))
print('bloom bytes',np.mean(mbs),'fill',np.mean(fills),'bloom items',np.mean(nbk))
