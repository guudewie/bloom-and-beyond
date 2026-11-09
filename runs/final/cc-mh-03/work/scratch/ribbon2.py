import numpy as np, time, random
def rib_build(hs, m, w):
    # hs: list of python ints (64-bit hashes, distinct). returns bytes of m bits or None
    coef=[0]*m; val=[0]*m
    span=m-w+1; mask=(1<<w)-1
    for h in hs:
        s=((h & 0xFFFFFFFF)*span)>>32
        c=(((h*0x9E3779B97F4A7C15)*0xD6E8FEB86659FD93>>(128-w)) & mask) | 1
        v=(h>>32)&1
        i=s
        while True:
            if coef[i]==0:
                coef[i]=c; val[i]=v; break
            c^=coef[i]; v^=val[i]
            if c==0:
                if v: return None
                break
            tz=(c & -c).bit_length()-1
            i+=tz; c>>=tz
    S=0; Z=0
    for i in range(m-1,-1,-1):
        ci=coef[i]
        z=(val[i] ^ (((ci>>1) & S).bit_count() & 1)) if ci else 0
        S=((S<<1)|z) & mask
        Z|=z<<i
    return Z.to_bytes((m+7)//8,'little')
def rib_query(Zb, m, w, h):
    span=m-w+1; mask=(1<<w)-1
    s=((h & 0xFFFFFFFF)*span)>>32
    c=(((h*0x9E3779B97F4A7C15)*0xD6E8FEB86659FD93>>(128-w)) & mask) | 1
    x=int.from_bytes(Zb[s>>3:(s>>3)+(w>>3)+2],'little')>>(s&7)
    return ((x & c).bit_count() & 1) == ((h>>32)&1)
if __name__=='__main__':
    rng=random.Random(1)
    for w in (64,128):
        for ratio in (1.02,1.03,1.04):
            n=20000; m=int(n*ratio)+w; fails=0; fp=None; t=time.time()
            for trial in range(5):
                hs=[rng.getrandbits(64) for _ in range(n)]
                # need multiplication mod 2^64 in c: keep only low 64 bits
                Z=rib_build(hs,m,w)
                if Z is None: fails+=1; continue
                assert all(rib_query(Z,m,w,h) for h in hs[:2000])
                fp=np.mean([rib_query(Z,m,w,rng.getrandbits(64)) for _ in range(5000)])
            print(w,ratio,'fails',fails,'time/build',round((time.time()-t)/5,3),'fp',fp)
