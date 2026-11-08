import sys, importlib, ast, numpy as np, math, pickle, collections
sys.path.insert(0,'scratch'); from load import load
P=load(); Q=pickle.load(open('scratch/queries.pkl','rb')); E=Q['E']
m=importlib.import_module(sys.argv[1])
for k,v in ast.literal_eval(sys.argv[2]).items(): setattr(m,k,v)
sh=m.train(P[i] for i in E[::2])
rng=np.random.default_rng(0); sel=rng.choice(E,60,replace=False)
sums=[m.build(P[i],sh) for i in sel]
md=m.model(sh)
dfs={n:(np.load(f'scratch/df{n}_g.npy'),np.load(f'scratch/df{n}_c.npy')) for n in [6]}
for L in [10,16]:
  for c in ['rare','medium','common']:
    cnt=collections.Counter(); ex=[]
    for q,d in Q[L][c][:100]:
        for i,s in zip(sel,sums):
            p=P[i]
            if q in p or not m.may_contain(s,q,sh): continue
            for n in range(5,L+1):
                w=[q[j:j+n] for j in range(L-n+1) if q[j:j+n] not in p]
                if w: cnt[n]+=1; 
                if w and len(ex)<6 and n<=6: ex.append((q,w[0]))
                if w: break
    tot=sum(cnt.values()); print(L,c,{k:round(v/tot,2) for k,v in sorted(cnt.items())}, ex[:4])
