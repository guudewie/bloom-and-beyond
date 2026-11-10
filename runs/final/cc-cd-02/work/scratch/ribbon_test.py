import numpy as np, time, random
MASK63=(1<<63)-1
def solve(starts, coeffs, fps, m):
    rowc=[0]*m; rowr=[0]*m
    for s,c,f in zip(starts,coeffs,fps):
        while True:
            rc=rowc[s]
            if rc==0:
                rowc[s]=c; rowr[s]=f; break
            c^=rc; f^=rowr[s]
            if c==0:
                if f: return None
                break
            t=(c&-c).bit_length()-1
            c>>=t; s+=t
    x=bytearray(m); W=0
    for i in range(m-1,-1,-1):
        c=rowc[i]
        b=(rowr[i]^((c>>1)&W).bit_count())&1 if c else 0
        x[i]=b; W=((W<<1)|b)&MASK63
    return x
rng=random.Random(1)
for over in (1.03,1.05,1.08,1.12):
    fails=0; t=time.time()
    for trial in range(10):
        n=5000; m=int(n*over)+64
        st=[rng.randrange(m-63) for _ in range(n)]; co=[rng.getrandbits(64)|1 for _ in range(n)]; fp=[rng.getrandbits(1) for _ in range(n)]
        x=solve(st,co,fp,m)
        if x is None: fails+=1; continue
        X=int.from_bytes(np.packbits(np.frombuffer(bytes(x),np.uint8),bitorder='little').tobytes(),'little')
        for s,c,f in zip(st[:200],co,fp):
            assert ((X>>s)&c).bit_count()&1==f
    print(over,fails,(time.time()-t)/10)
