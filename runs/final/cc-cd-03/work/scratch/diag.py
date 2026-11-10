import numpy as np, pickle, importlib.util, sys
spec=importlib.util.spec_from_file_location('m','summary.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
offs=np.load('scratch/offs.npy'); data=open('scratch/all.bin','rb').read()
import glob
cand,rows=pickle.load(open(glob.glob('scratch/collect_*')[0],'rb'))
stop4,entries,nb=m._cluster(cand,rows); shared=m._pack(stop4,entries,nb)
S=m._parse(shared)
print('dict entries',{n:len(entries[n][0]) for n in m.NS},'clusters',nb,'bloom bits',S['bloom'])
fd=[];fb=[];nitems=[]
for i in range(0,9423,50):
    s=m.build(data[offs[i]:offs[i+1]],shared)
    bits=np.unpackbits(np.frombuffer(s,np.uint8),bitorder='little')
    base=m.HEADER*8
    fd.append(bits[base:base+nb].mean()); fb.append(bits[base+nb:].mean())
print('dict fill %.3f bloom fill %.3f (p10 %.3f p90 %.3f)'%(np.mean(fd),np.mean(fb),np.percentile(fb,10),np.percentile(fb,90)))
cells,truth=pickle.load(open('scratch/queries.pkl','rb'))
EV=list(range(0,9423,10))
parts=[data[offs[i]:offs[i+1]] for i in EV]
sums=[m.build(b,shared) for b in parts]
base=m.HEADER*8
for key in [(6,'absent'),(6,'rare'),(6,'medium'),(6,'common'),(10,'medium')]:
    cnt={'order':0,'bloomFP':0,'dictFP':0,'mixed':0,'other':0}
    for qi,(q,_) in enumerate(cells[key]):
        g4=[q[i:i+4] for i in range(len(q)-3)]
        for pi,b in enumerate(parts):
            if truth[key][qi,pi]: continue
            if not m.may_contain(sums[pi],q,shared): continue
            absent=[g for g in g4 if g not in b]
            if not absent: cnt['order']+=1; continue
            kinds=set()
            for g in absent:
                c=int.from_bytes(g,'little')
                if c in S['stopset']: kinds.add('stop')
                elif c in S['dicmap'][4]: kinds.add('dict')
                else: kinds.add('bloom')
            if kinds=={'bloom'}: cnt['bloomFP']+=1
            elif kinds=={'dict'}: cnt['dictFP']+=1
            elif 'stop' in kinds and len(kinds)==1: cnt['other']+=1
            else: cnt['mixed']+=1
    print(key,cnt)
