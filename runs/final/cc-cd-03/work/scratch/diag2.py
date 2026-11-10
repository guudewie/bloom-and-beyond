import numpy as np, pickle, importlib.util
spec=importlib.util.spec_from_file_location('m','summary.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.LONG_2ND=False
offs=np.load('scratch/offs.npy'); data=open('scratch/all.bin','rb').read()
ck='scratch/collect_%s_%s_%s.pkl'%(m.STEP,m.SPLIT_A,'-'.join('%d:%d'%kv for kv in sorted(m.CAND.items())))
cand,rows=pickle.load(open(ck,'rb'))
shared=m._pack(*m._cluster(cand,rows)); S=m._parse(shared)
cells,truth=pickle.load(open('scratch/queries.pkl','rb'))
EV=list(range(0,9423,10)); parts=[data[offs[i]:offs[i+1]] for i in EV]
sums=[m.build(b,shared) for b in parts]
tot={}
for key in cells:
    cnt={'order':0,'bloom':0,'dict':0,'pot':0}
    for qi,(q,_) in enumerate(cells[key]):
        g4=[q[i:i+4] for i in range(len(q)-3)]
        pot=(~truth[key][qi]).sum()
        for pi,b in enumerate(parts):
            if truth[key][qi,pi]: continue
            if not m.may_contain(sums[pi],q,shared): continue
            absent=[g for g in g4 if g not in b]
            w=1/pot
            if not absent: cnt['order']+=w; continue
            if any(int.from_bytes(g,'little') in S['dicmap'][4] for g in absent): cnt['dict']+=w
            else: cnt['bloom']+=w
    print(key,{k:round(v/100,3) for k,v in cnt.items()})
