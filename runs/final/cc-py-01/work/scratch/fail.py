import sys,pickle; sys.path.insert(0,'scratch')
from common import *
import importlib.util
spec=importlib.util.spec_from_file_location('prog','scratch/v4.py'); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
sh=open('scratch/sh7.bin','rb').read(); S=M.get_shared(sh)
Q=pickle.load(open('scratch/queries1.pkl','rb'))
U=list(range(0,9423,9))[::6]; Ui=list(range(0,1047,6))
P=[part(i) for i in U]; SM=[M.build(p,sh) for p in P]
from collections import Counter
for cell in [(6,'absent'),(6,'rare'),(6,'medium'),(10,'medium')]:
    cnt=Counter()
    for q in Q:
        if (q[0],q[1])!=cell: continue
        fx,rib,bl=M.query_info(q[2],S)
        for j,p in enumerate(P):
            if q[2] in p: continue
            if M.may_contain(SM[j],q[2],sh):
                cnt['rib' if rib else 'allV4']+=1
            else: cnt['skipped']+=1
    print(cell,cnt)
