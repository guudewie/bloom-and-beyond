import numpy as np, time
M=np.uint64(0xFFFFFFFFFFFFFFFF)
def slots(keys, seg, seed):
    h=(keys ^ np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(29); h *= np.uint64(0xBF58476D1CE4E5B9); h ^= h >> np.uint64(32)
    a=(h & np.uint64(0x1FFFFF)) % np.uint64(seg)
    b=((h >> np.uint64(21)) & np.uint64(0x1FFFFF)) % np.uint64(seg) + np.uint64(seg)
    c=((h >> np.uint64(42)) & np.uint64(0x1FFFFF)) % np.uint64(seg) + np.uint64(2*seg)
    return np.stack([a,b,c],1).astype(np.int64), (h >> np.uint64(63))   # slots, 1-bit fp (top bit)
def build_xor(keys, nslots, seed, r=1, fpbits=None):
    seg=nslots//3; n=len(keys)
    S,fp=slots(keys,seg,seed)
    cnt=np.bincount(S.ravel(),minlength=3*seg)
    kid=np.arange(n,dtype=np.float64)
    sm=np.bincount(S.ravel(),weights=np.repeat(kid,3),minlength=3*seg)
    alive=np.ones(n,bool); order=[]; rounds=0
    while True:
        q=np.nonzero(cnt==1)[0]
        if len(q)==0: break
        ks=sm[q].astype(np.int64)
        ks,ix=np.unique(ks,return_index=True); q=q[ix]
        ks_ok=alive[ks]; ks=ks[ks_ok]; q=q[ks_ok]
        if len(ks)==0: break
        alive[ks]=False; order.append((ks,q)); rounds+=1
        ss=S[ks].ravel()
        cnt-=np.bincount(ss,minlength=3*seg); sm-=np.bincount(ss,weights=np.repeat(ks.astype(np.float64),3),minlength=3*seg)
    if alive.any(): return None, rounds
    B=np.zeros(3*seg,np.uint8)
    fv=fp.astype(np.uint8) if fpbits is None else fpbits
    for ks,q in reversed(order):
        sl=S[ks]
        v=fv[ks]^B[sl[:,0]]^B[sl[:,1]]^B[sl[:,2]]   # B[q] currently 0 so xor of all 3 is xor of others
        B[q]=v
    return B, rounds
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for n in [5000,35000]:
        keys=rng.integers(0,2**63,n,dtype=np.uint64)
        for ovh in [1.23,1.2]:
            fails=0; t=time.time(); R=[]
            for seed in range(20):
                B,r=build_xor(keys,int(ovh*n)+32,seed); R.append(r)
                if B is None: fails+=1
            print(n,ovh,'fails',fails,'rounds',np.mean(R),'time/build %.3f'%((time.time()-t)/20))
        B,_=build_xor(keys,int(1.23*n)+32,1)
        S,fp=slots(keys,(int(1.23*n)+32)//3,1)
        assert ((B[S[:,0]]^B[S[:,1]]^B[S[:,2]])==fp.astype(np.uint8)).all()
        other=rng.integers(0,2**63,100000,dtype=np.uint64); S,fp=slots(other,(int(1.23*n)+32)//3,1)
        print('fpr',((B[S[:,0]]^B[S[:,1]]^B[S[:,2]])==fp.astype(np.uint8)).mean())
