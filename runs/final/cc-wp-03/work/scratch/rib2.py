import numpy as np, time
def rib_build(starts, coefs, vals, m, W):
    coef=[0]*m; val=[0]*m
    for s,c,v in zip(starts,coefs,vals):
        while True:
            cs=coef[s]
            if cs==0:
                coef[s]=c; val[s]=v; break
            c^=cs; v^=val[s]
            if c==0:
                if v: return None
                break
            tz=(c&-c).bit_length()-1
            c>>=tz; s+=tz
    sol=bytearray(m); win=0; M=(1<<(W-1))-1
    for i in range(m-1,-1,-1):
        c=coef[i]
        b=(val[i]^((c>>1)&win).bit_count())&1 if c else 0
        sol[i]=b; win=((win<<1)|b)&M
    return sol
rng=np.random.default_rng(1)
m=48000
for W in [64,128]:
    for load in ([0.95,0.96] if W==64 else [0.97,0.98,0.99]):
        n=int(m*load); fails=0; t=time.time()
        for rep in range(6):
            st=rng.integers(0,m-W+1,n).tolist()
            co=[(int(a)<<64|int(b))&((1<<W)-1)|1 for a,b in zip(rng.integers(0,2**63,n),rng.integers(0,2**63,n))]
            co=[c|(1<<(W-1)) if rng.random()<.5 else c for c in co]
            va=rng.integers(0,2,n).tolist()
            if rib_build(st,co,va,m,W) is None: fails+=1
        print(W,load,'fails',fails,'/6 %.3fs'%((time.time()-t)/6),flush=True)
