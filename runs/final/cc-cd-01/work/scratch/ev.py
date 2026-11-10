import sys, os, time, pickle, importlib.util
sys.path.insert(0,'scratch')
from common import *
ev,cells=pickle.load(open('scratch/queries.pkl','rb'))
if not os.path.exists('scratch/truth.pkl'):
    T={k:np.array([[q in part(i) for i in ev] for q in qs]) for k,qs in cells.items()}
    pickle.dump(T,open('scratch/truth.pkl','wb'))
T=pickle.load(open('scratch/truth.pkl','rb'))
def run(path, trainstep=1, nev=800):
    if isinstance(path,str):
        spec=importlib.util.spec_from_file_location('m',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    else: m=path
    t=time.time()
    shared=m.train(part(i) for i in range(0,9423,trainstep)) if hasattr(m,'train') else b''
    t1=time.time()
    S=[m.build(part(i),shared) for i in ev[:nev]]
    t2=time.time()
    budget=6250-(len(shared)+9422)//9423
    mx=max(len(s) for s in S)
    res={}; bad=0; nq=0
    for k,qs in cells.items():
        sk=tot=0
        for qi,q in enumerate(qs):
            tr=T[k][qi][:nev]
            for j,s in enumerate(S):
                r=m.may_contain(s,q,shared); nq+=1
                if not r:
                    if tr[j]: bad+=1
                    else: sk+=1
            tot+=(~tr).sum()
        res[k]=sk/tot
    t3=time.time()
    sc=np.mean(list(res.values()))
    print(f'SCORE {sc:.4f} bad={bad} shared={len(shared)} maxsum={mx}/{budget} train {t1-t:.0f}s build {(t2-t1)/nev*1000:.1f}ms/part answer {(t3-t2)/nq*1e6:.1f}us/q')
    print('  '+' '.join(f'{k[0]}{k[1][0]}:{v:.3f}' for k,v in res.items()))
    return sc
if __name__=='__main__':
    ts=int(sys.argv[2]) if len(sys.argv)>2 else 10
    run(sys.argv[1],ts)
