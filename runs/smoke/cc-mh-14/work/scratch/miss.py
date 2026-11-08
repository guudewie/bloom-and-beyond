import sys, importlib, ast, numpy as np, math, pickle
sys.path.insert(0,'scratch'); from load import load
P=load(); Q=pickle.load(open('scratch/queries.pkl','rb')); E=Q['E']
m=importlib.import_module(sys.argv[1])
for k,v in ast.literal_eval(sys.argv[2]).items(): setattr(m,k,v)
sh=m.train(P[i] for i in E[::2])
rng=np.random.default_rng(0); sel=rng.choice(E,100,replace=False)
sums=[m.build(P[i],sh) for i in sel]
md=m.model(sh)
for L,c in [(6,'medium'),(10,'medium'),(16,'common'),(6,'absent')]:
    print('==',L,c)
    for q,d in Q[L][c][:25]:
        dp,bp=m.probes(q,sh)
        pot=sk=0
        for i,s in zip(sel,sums):
            if q in P[i]: continue
            pot+=1; sk+= not m.may_contain(s,q,sh)
        # which dict grams
        dg=[q[j:j+n] for n in sorted(md.dict_ns) for j in range(L-n+1) if m.py_hash(q[j:j+n]) in md.index]
        print(f'{sk/max(pot,1):.2f} df={d} {q!r} ndict={len(dp)} nbloom={len(bp)} dict={dg[:8]}')
