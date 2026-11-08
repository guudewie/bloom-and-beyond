import numpy as np, sys, pickle
sys.path.insert(0,'scratch'); from load import load
P=load(); Q=pickle.load(open('scratch/queries.pkl','rb')); E=Q['E']
rng=np.random.default_rng(0); sel=rng.choice(E,100,replace=False)
for L in [6,10,16]:
  for c,ql in Q[L].items():
    row=[]
    for n in [2,3,4,5,6,8,12]:
      if n>L: row.append(float('nan'));continue
      sk=pot=0
      for q,_ in ql[:100]:
        grams=[q[i:i+n] for i in range(L-n+1)]
        for i in sel:
          p=P[i]
          if q in p: continue
          pot+=1
          if any(g not in p for g in grams): sk+=1
      row.append(sk/pot)
    print(L,c,' '.join(f'{x:.3f}' for x in row),flush=True)
