import pickle,sys,importlib.util,time
import numpy as np
mod=sys.argv[1]
spec=importlib.util.spec_from_file_location('m',mod);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
T=pickle.load(open('scratch/b/train_s.pkl','rb'));E=pickle.load(open('scratch/b/eval_s.pkl','rb'));Q=pickle.load(open('scratch/b/q.pkl','rb'))
t=time.time();sh=m.train(iter(T));print('train',time.time()-t,len(sh))
t=time.time();S=[m.build(x,sh) for x in E];print('build/part',(time.time()-t)/len(E),max(map(len,S)))
tot=[]
t=time.time()
for L in (6,10,16):
    row=[]
    for c,qs in Q[L].items():
        r=[]
        for q in qs:
            has=[q in x for x in E]
            ans=[m.may_contain(s,q,sh) for s in S]
            assert all(a for a,h in zip(ans,has) if h),'UNSOUND'
            lack=len(E)-sum(has)
            if lack==0: continue
            r.append(sum(1 for a,h in zip(ans,has) if not h and not a)/lack)
        row.append(np.mean(r))
    print(L,' '.join('%.3f'%x for x in row));tot+=row
print('score %.4f'%np.mean(tot),'ans',time.time()-t)
