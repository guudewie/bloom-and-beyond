# usage: python scratch/fast.py prog.py step '{"THETA":{...},...}'
import sys,pickle,time,importlib.util,math,json,os; sys.path.insert(0,'scratch')
from common import *
prog=sys.argv[1]; step=int(sys.argv[2]); cfg=json.loads(sys.argv[3]) if len(sys.argv)>3 else {}
spec=importlib.util.spec_from_file_location('m',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for k,v in cfg.items():
    if k=='THETA' and isinstance(v,dict): v={int(a):b for a,b in v.items()}
    if isinstance(v,list): v=tuple(v)
    setattr(m,k,v)
cells,allq,T,nq=pickle.load(open('scratch/truth.pkl','rb'))
EV=list(range(0,6926,7))
N=693
import hashlib
ck='scratch/sh_'+hashlib.md5((os.path.basename(prog)+json.dumps({k:v for k,v in cfg.items() if k not in ('CLASS_FRAC',)},sort_keys=True)+os.environ.get('CSTEP','35')).encode()).hexdigest()
if os.path.exists(ck): shared=open(ck,'rb').read()
elif hasattr(m,'Dict'):
    t0=time.time(); shared=m.train(part(i) for i in range(6926)); print('train time',round(time.time()-t0,1),flush=True)
elif hasattr(m,'select_levels'):
    t0=time.time()
    dfs=[(np.load(f'scratch/df{n}_g.npy'),np.load(f'scratch/df{n}_c.npy')/N) for n in m.LENS]
    levels=m.select_levels(dfs); kids=m._children(levels); st=m.cond_stats_init(levels)
    for i in range(5,6926,int(os.environ.get('CSTEP','35'))): m.cond_stats_add(st,levels,kids,np.frombuffer(part(i),dtype=np.uint8))
    shared=m.make_shared(levels,st,m.class_lists(dfs,levels)) if hasattr(m,'class_lists') else m.make_shared(levels,st); print('shared time',round(time.time()-t0,1),[len(l) for l in levels],flush=True)
elif hasattr(m,'shared_from_stats'):
    shared=m.shared_from_stats(lambda n:(np.load(f'scratch/df{n}_g.npy'),np.load(f'scratch/df{n}_c.npy')/N))
else:
    dfs,nss,gss=[],[],[]
    for n in m.LENS:
        g=np.load(f'scratch/df{n}_g.npy'); p=np.load(f'scratch/df{n}_c.npy')/N
        k=p>=m.THETA[n]; dfs.append(p[k]); nss.append(np.full(k.sum(),n)); gss.append(g[k])
    shared=m.make_shared(np.concatenate(dfs),np.concatenate(nss),np.concatenate(gss))
open(ck,'wb').write(shared)
budget=6250-math.ceil(len(shared)/6926)
pidx=list(range(0,len(EV),step))
t=time.time(); S=[m.build(part(EV[j]),shared) for j in pidx]; bt=time.time()-t
mx=max(len(s) for s in S)
t=time.time()
R=np.array([[m.may_contain(s,q,shared) for s in S] for q in allq],dtype=bool)
at=time.time()-t
Tm=T[:,pidx]
viol=int((~R & Tm).sum())
i=0; tot=[]; out=[]
for k in sorted(cells):
    n=len(cells[k]); r=R[i:i+n]; tt=Tm[i:i+n]; i+=n
    s=(~r).sum()/(~tt).sum(); tot.append(s); out.append(f'{k[0]}{k[1][:2]}={s:.3f}')
print(f'SCORE {np.mean(tot):.4f} shared={len(shared)} max={mx}/{budget} build={bt/len(S):.3f} us/chk={at/R.size*1e6:.2f} VIOL={viol}', ' '.join(out), json.dumps(cfg), flush=True)
