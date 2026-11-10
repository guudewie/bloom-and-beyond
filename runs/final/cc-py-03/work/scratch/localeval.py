import sys, importlib.util, time, pickle, numpy as np
from common import *
from mkq import E
from multiprocessing import Pool
prog=sys.argv[1]; NPART=int(sys.argv[2]) if len(sys.argv)>2 else 300
TRAIN_STEP=int(sys.argv[3]) if len(sys.argv)>3 else 1   # train iterates all partitions (step) 
def load():
    spec=importlib.util.spec_from_file_location('prog',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
M=load()
for kv in sys.argv[4:]:
    k,v=kv.split('=',1); setattr(M,k,eval(v))
D=pickle.load(open('sim.pkl','rb'))
SUB=E[:NPART]
def b(i):
    return M.build(part(i),SH)
if __name__=='__main__':
    t=time.time()
    # train over every TRAIN_STEP-th partition (program itself subsamples by its STEP)
    SH=M.train(part(i) for i in range(0,9423,TRAIN_STEP))
    print('train',time.time()-t,'shared',len(SH),flush=True)
    pickle.dump(SH,open('/tmp/sh.pkl','wb'))
    t=time.time()
    with Pool(5) as p: sums=p.map(b,SUB)
    print('build',time.time()-t,'max',max(map(len,sums)),'budget',M.budget(SH),flush=True)
    qs=D['q']; cells=D['cells']; contains=D['contains'][:,:NPART]
    t=time.time()
    pr=np.zeros((len(qs),NPART),bool)
    viol=0
    for j,s in enumerate(sums):
        for i,q in enumerate(qs):
            r=M.may_contain(s,q,SH)
            pr[i,j]=not r
            if not r and contains[i,j]: viol+=1
    el=time.time()-t
    print('answer',el,'per pair us',el/pr.size*1e6,'viol',viol)
    res={}
    df=np.array(D['df'])/1000
    for c in sorted(set(cells),key=lambda c:(int(c.split('/')[0]),['absent','rare','medium','common'].index(c.split('/')[1]))):
        sel=np.array([x==c for x in cells])
        if c.endswith('common'): sel&=df<=0.8
        pot=~contains[sel]; res[c]=(pr[sel]&pot).sum()/pot.sum()
    print(' '.join(f'{c}:{v:.3f}' for c,v in res.items()))
    print('SCORE',np.mean(list(res.values())))
