import sys,pickle,importlib.util,numpy as np,time
sel,qs,rows=pickle.load(open('scratch/data.pkl','rb'))
spec=importlib.util.spec_from_file_location('m',sys.argv[1]);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
t=time.time()
sh=m.train(iter(sel));print('shared',len(sh),time.time()-t)
S=[m.build(p,sh) for p in sel];print('built',time.time()-t, max(map(len,S)))
cells={}
for q,r in zip(qs,rows):
    ans=np.array([m.may_contain(s,q,sh) for s in S])
    assert not (~ans & r).any(),"unsound"
    n=(~r).sum()
    if n==0: continue
    f=r.mean(); g='absent' if f==0 else 'rare' if f<=.01 else 'med' if f<=.2 else 'common'
    cells.setdefault((len(q),g),[]).append((~ans&~r).sum()/n)
for k in sorted(cells):print(k,len(cells[k]),round(np.mean(cells[k]),3))
print('score',np.mean([np.mean(v) for v in cells.values()]),time.time()-t)
