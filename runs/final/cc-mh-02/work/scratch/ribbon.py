import numpy as np, time
import sys
W=int(sys.argv[1])
def build_ribbon(starts, coefs, res, m):
    """starts: list int, coefs: list int (bit0 set), res: list 0/1. returns bytes of m bits or None"""
    C=[0]*m; R=[0]*m
    for s,c,r in zip(starts,coefs,res):
        i=s
        while True:
            ci=C[i]
            if ci==0:
                C[i]=c; R[i]=r; break
            c^=ci; r^=R[i]
            if c==0:
                if r: return None
                break
            j=(c&-c).bit_length()-1
            c>>=j; i+=j
    B=bytearray((m+7)//8)
    win=0; mask=(1<<(W-1))-1
    for i in range(m-1,-1,-1):
        c=C[i]
        if c:
            b=R[i]^((c>>1)&win).bit_count()&1
        else: b=0
        if b: B[i>>3]|=1<<(i&7)
        win=((win<<1)|b)&mask
    return bytes(B)
def query(B,s,c,r):
    x=int.from_bytes(B[s>>3:(s>>3)+W//8+1],'little')>>(s&7)
    return ((x&c).bit_count()&1)==r
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for n,ratio in [(30000,1.01),(30000,1.02),(30000,1.03),(30000,1.05)]:
        m=int(n*ratio); ok=0; t=time.time()
        for trial in range(5):
            h=rng.integers(0,2**63,size=(n,3),dtype=np.int64)
            st=(h[:,0]%(m-W+1)).tolist(); co=[(int(a)<<64|int(b))&((1<<W)-1)|1 for a,b in zip(h[:,1],rng.integers(0,2**63,size=n))]; re=(h[:,2]&1).tolist()
            B=build_ribbon(st,co,re,m)
            if B is not None:
                ok+=1
                assert all(query(B+b"\0"*(W//8+1),s,c,r) for s,c,r in zip(st,co,re))
        print(n,ratio,ok,'/5', (time.time()-t)/5)
