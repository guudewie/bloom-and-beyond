import numpy as np, pickle, sys
exec(open('opt2.py').read().split("s=np.zeros(G)")[0])
BE=[0]+list(B)+[1.01]
def cfg(spec,m=6150*8,detail=False):
    s=np.zeros(G); k=np.ones(G)
    for n,(lo,hi,sv,kv) in spec.items():
        for b in range(NB):
            if BE[b]>=lo-1e-9 and BE[b+1]<=hi+1e-9: s[gi(n,b)]=sv; k[gi(n,b)]=kv
    return score(s,k,m,detail)
tests={
 'base':{4:(0,0.9,1,1)},
 'A':{4:(0,0.9,1,1),12:(0.2,0.9,1,1)},
 'B':{4:(0,0.9,1,1),12:(0.2,0.9,0.5,1),8:(0.2,0.9,0.25,1)},
 'C':{4:(0,0.9,1,1),16:(0.2,0.9,1,1),10:(0.2,0.9,0.5,1)},
 'D':{4:(0,0.9,1,1),16:(0.1,0.9,1,1),10:(0.2,0.9,0.5,1)},
 'E':{4:(0,0.9,1,1),16:(0.1,0.9,1,1),10:(0.2,0.9,0.5,1),6:(0.2,0.9,0.25,1)},
 'F':{4:(0,0.9,1,1),16:(0.1,0.9,1,1),12:(0.2,0.9,0.5,1),8:(0.2,0.9,0.25,1)},
 'G':{4:(0,0.9,1,1),16:(0.1,1,1,1),10:(0.2,1,0.5,1)},
}
for nm,sp in tests.items():
    v,r=cfg(sp,detail=True); print(nm,round(v,4),np.round(r,2))
