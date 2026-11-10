import numpy as np, time
M64=(1<<64)-1
W=64
def mix(x):
    x=(x^(x>>31))*0x7FB5D329728EA185 & M64
    x=(x^(x>>27))*0x81DADEF4BC2DD44D & M64
    return x^(x>>33)
def solve(keys, m, col):
    """keys: list of python ints (hashes). Returns solution int of m bits or None."""
    rows_c=[0]*m; rows_r=[0]*m
    span=m-W+1
    for h in keys:
        x=mix(h ^ (col*0x9E3779B97F4A7C15 & M64))
        s=(x>>32)%span
        c=(mix(x)|1)&M64
        r=(x>>7)&1
        while True:
            rc=rows_c[s]
            if rc==0:
                rows_c[s]=c; rows_r[s]=r; break
            c^=rc; r^=rows_r[s]
            if c==0:
                if r: return None
                break
            tz=(c&-c).bit_length()-1
            s+=tz; c>>=tz
    # back substitution
    z=0; win=0
    out=bytearray((m+7)//8+9)
    for i in range(m-1,-1,-1):
        c=rows_c[i]
        if c:
            b=rows_r[i]^(((c>>1)&win).bit_count()&1)
        else:
            b=0
        win=((win<<1)|b)&M64
        if b: out[i>>3]|=1<<(i&7)
    return bytes(out[:(m+7)//8])
def check(Z, m, h, col):
    x=mix(h ^ (col*0x9E3779B97F4A7C15 & M64))
    s=(x>>32)%(m-W+1)
    c=(mix(x)|1)&M64
    r=(x>>7)&1
    win=int.from_bytes(Z[s>>3:(s>>3)+9],'little')>>(s&7)
    return ((c&win).bit_count()&1)==r
if __name__=='__main__':
    rng=np.random.default_rng(1)
    for n,load in ((16000,0.95),(16000,0.97),(16000,0.98)):
        keys=[int(v) for v in rng.integers(0,2**63,n)]
        m=int(n/load)+W
        t=time.time(); Z=solve(keys,m,0); dt=time.time()-t
        if Z is None: print(n,load,'FAIL',dt); continue
        ok=all(check(Z,m,k,0) for k in keys)
        fp=np.mean([check(Z,m,int(v),0) for v in rng.integers(0,2**63,20000)])
        print(n,load,'ok',ok,'fp',fp,'time',dt)
