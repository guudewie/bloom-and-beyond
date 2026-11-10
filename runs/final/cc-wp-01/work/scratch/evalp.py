import sys,pickle,time,importlib.util,math,hashlib,os; sys.path.insert(0,'scratch')
from common import *
prog=sys.argv[1]; step=int(sys.argv[2]) if len(sys.argv)>2 else 1
spec=importlib.util.spec_from_file_location('m',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cells,allq,T,nq=pickle.load(open('scratch/truth.pkl','rb'))
EV=list(range(0,6926,7))
src=open(prog,'rb').read()
key=hashlib.md5(src[:src.find(b'#ENDTRAIN')] if b'#ENDTRAIN' in src else src).hexdigest()
cache=f'scratch/shared_{key}.bin'
t=time.time()
if hasattr(m,'train'):
    if os.path.exists(cache): shared=open(cache,'rb').read()
    else:
        shared=m.train(part(i) for i in range(6926)); open(cache,'wb').write(shared)
else: shared=b''
print('train',round(time.time()-t,1),'shared',len(shared),flush=True)
budget=6250-math.ceil(len(shared)/6926)
pidx=list(range(0,len(EV),step))
t=time.time(); S=[m.build(part(EV[j]),shared) for j in pidx]; bt=time.time()-t
mx=max(len(s) for s in S)
print('build/part',round(bt/len(S),3),'max',mx,'budget',budget,'OK' if mx<=budget else 'OVER',flush=True)
t=time.time()
R=np.array([[m.may_contain(s,q,shared) for s in S] for q in allq],dtype=bool)
at=time.time()-t
Tm=T[:,pidx]
viol=int((~R & Tm).sum())
print('answer us/check',round(at/R.size*1e6,2),'proj full',round(at/R.size*8311200,1),'VIOLATIONS',viol)
i=0; tot=[]
out=[]
for k in sorted(cells):
    n=len(cells[k]); r=R[i:i+n]; tt=Tm[i:i+n]; i+=n
    prunable=(~tt).sum(); pr=(~r).sum()
    s=pr/prunable if prunable else 1; tot.append(s); out.append(f'{k[0]}/{k[1][:3]}={s:.3f}')
print(' '.join(out)); print('SCORE',round(np.mean(tot),4))
