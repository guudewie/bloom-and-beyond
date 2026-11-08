import sys, importlib, ast, numpy as np, math, pickle
sys.path.insert(0,'scratch'); from load import load
P=load(); Q=pickle.load(open('scratch/queries.pkl','rb')); E=Q['E']
m=importlib.import_module(sys.argv[1])
for k,v in ast.literal_eval(sys.argv[2]).items(): setattr(m,k,v)
sh=m.train(P[i] for i in E[::2])
rng=np.random.default_rng(0); sel=rng.choice(E,80,replace=False)
sums=[m.build(P[i],sh) for i in sel]
md=m.model(sh)
for L in [6,10,16]:
  for c in ['absent','rare','medium','common']:
    st=np.zeros(4)
    for q,d in Q[L][c][:100]:
        grams={}
        for n in sorted(md.dict_ns|set(m.BLOOM)):
            for j in range(L-n+1):
                g=q[j:j+n]; h=m.py_hash(g)
                if n in md.dict_ns and h in md.index: grams[g]='d'
                elif n in m.BLOOM and (h>>32) not in md.stopset: grams[g]='b'
        for i,s in zip(sel,sums):
            p=P[i]
            if q in p: continue
            if not m.may_contain(s,q,sh): st[0]+=1; continue
            absd=[g for g,t in grams.items() if t=='b' and g not in p]
            if absd: st[1]+=1   # bloom FP
            else:
                # any longer gram absent?
                st[2 if any(q[j:j+n] not in p for n in range(5,L) for j in range(L-n+1)) else 3]+=1
    st/=st.sum()
    print(L,c,'skipped %.2f bloomFP %.2f uncovered %.2f nowitness<L %.2f'%tuple(st))
