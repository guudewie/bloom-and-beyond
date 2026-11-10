import numpy as np, time
W=64; MASK=(1<<W)-1
def rib_build(starts, coefs, vals, m):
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
    sol=bytearray(m); win=0; M63=(1<<(W-1))-1
    for i in range(m-1,-1,-1):
        c=coef[i]
        if c:
            b=(val[i]^((c>>1)&win).bit_count())&1
        else: b=0
        sol[i]=b; win=((win<<1)|b)&M63
    return sol
if __name__=='__main__':
    rng=np.random.default_rng(1)
    for n in [35000]:
        for load in [0.95,0.97,0.98]:
            m=int(n/load); fails=0; t=time.time()
            for rep in range(5):
                st=rng.integers(0,m-W+1,n).tolist(); co=(rng.integers(0,2**63,n,dtype=np.uint64)|np.uint64(1)).tolist()
                co=[int(c)|(int(rng.integers(0,2))<<63) for c in co]
                va=rng.integers(0,2,n).tolist()
                sol=rib_build(st,co,va,m)
                if sol is None: fails+=1; continue
                bits=np.array(sol,np.uint8)
                # verify few
                for s,c,v in list(zip(st,co,va))[:2000]:
                    x=0
                    for j in range(W):
                        if (c>>j)&1: x^=bits[s+j]
                    assert x==v
            print(n,load,'fails',fails,'%.3fs/build'%((time.time()-t)/5),flush=True)
