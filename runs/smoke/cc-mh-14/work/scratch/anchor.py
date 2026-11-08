import numpy as np, sys, pickle, re
sys.path.insert(0,'scratch'); from load import load
P=load(); Q=pickle.load(open('scratch/queries.pkl','rb')); E=Q['E']
rng=np.random.default_rng(0); sel=rng.choice(E,60,replace=False)
def anch(b,n):
    return [b[i:i+n] for i in range(len(b)-n+1) if b[i]==32]
for n in [5,6,8]:
    sets=[set(anch(P[i],n)) for i in sel]
    print('n',n,'distinct anchored per part',np.mean([len(s) for s in sets]))
    for L in [6,10,16]:
        row=[]
        for c in ['absent','rare','medium','common']:
            sk=pot=0; has=0
            for q,_ in Q[L][c][:100]:
                a=set(anch(q,n)); has+=bool(a)
                for i,s in zip(sel,sets):
                    if q in P[i]: continue
                    pot+=1; sk+= any(x not in s for x in a)
            row.append(f'{c}:{sk/pot:.2f}(q{has})')
        print('  ',L,' '.join(row))
