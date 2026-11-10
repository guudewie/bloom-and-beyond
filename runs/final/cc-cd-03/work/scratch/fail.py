import numpy as np, pickle, importlib.util, glob, sys
spec=importlib.util.spec_from_file_location('m','summary.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
offs=np.load('scratch/offs.npy'); data=open('scratch/all.bin','rb').read()
ck='scratch/collect_%s_%s_%s.pkl'%(m.STEP,m.SPLIT_A,'-'.join('%d:%d'%kv for kv in sorted(m.CAND.items())))
cand,rows=pickle.load(open(ck,'rb'))
shared=m._pack(*m._cluster(cand,rows)); pickle.dump(shared,open('scratch/shared_cur.pkl','wb'))
cells,truth=pickle.load(open('scratch/queries.pkl','rb'))
EV=list(range(0,9423,10)); parts=[data[offs[i]:offs[i+1]] for i in EV]
sums=[m.build(b,shared) for b in parts]
pickle.dump(sums,open('scratch/sums_cur.pkl','wb'))
for key in [(6,'common'),(10,'common'),(6,'medium')]:
    out=[]
    for qi,(q,d) in enumerate(cells[key]):
        fails=sum(1 for pi in range(len(parts)) if not truth[key][qi,pi] and m.may_contain(sums[pi],q,shared))
        pot=(~truth[key][qi]).sum()
        out.append((fails,pot,q))
    out.sort(reverse=True)
    print(key,[(f,p,q) for f,p,q in out[:25]])
