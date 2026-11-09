from sim2 import *
import itertools
THS=[t for t in TH[1:-1]]
best=({4:0.9},[4]); bs=evaluate(*best)
improved=True
while improved:
    improved=False
    cands=[]
    dic,bl=best
    for n in range(3,17):
        for th in THS+[None]:
            d=dict(dic)
            if th is None: d.pop(n,None)
            else: d[n]=th
            cands.append((d,bl))
        nb=sorted(set(bl)^{n})
        if nb: cands.append((dic,nb))
    for c in cands:
        s=evaluate(*c)
        if s>bs+1e-5: bs,best,improved=s,c,True
    print(round(bs,4),best,flush=True)
evaluate(*best,verbose=True)
