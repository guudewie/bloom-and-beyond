import sys,importlib.util,numpy as np,pickle
from common import *
from mkq import E
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
SH=M.train(part(i) for i in range(0,9423,4))
S=M.unpack_shared(SH)
D=pickle.load(open('sim.pkl','rb'))
qs=D['q']; cells=np.array(D['cells']); NP=100
cont=D['contains'][:,:NP]
cats={}
d4=M._fam_dict(S,4)
for j in range(NP):
    t=part(E[j]); s=M.build(t,SH)
    buf=np.frombuffer(t,np.uint8)
    U4=set(np.unique(M.np_hashes(buf,4)).tolist())
    for i,q in enumerate(qs):
        if cont[i,j]: continue
        c=cells[i]
        r=M.may_contain(s,q,SH)
        st=cats.setdefault(c,np.zeros(5))
        st[0]+=1
        if not r: st[1]+=1; continue
        # why not pruned
        if len(q)<4: continue
        hs=[M.py_hash(q[k:k+4]) for k in range(len(q)-3)]
        absent=[h for h in hs if h not in U4]
        if not absent: st[2]+=1   # order problem
        else:
            ing=[h for h in absent if d4.get(h>>32) is not None]
            if len(ing)==len(absent): st[3]+=1  # all absent grams are grouped/stop -> group FPR
            else: st[4]+=1  # some absent gram in bloom (bloom FPR)
for c in sorted(cats,key=lambda c:(int(c.split('/')[0]),c.split('/')[1])):
    st=cats[c]; print(c,'pruned %.3f order %.3f groupFPR %.3f bloomFPR %.3f'%(st[1]/st[0],st[2]/st[0],st[3]/st[0],st[4]/st[0]))
