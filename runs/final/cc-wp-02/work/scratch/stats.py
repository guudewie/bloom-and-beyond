import numpy as np
offs=np.load('scratch/offs.npy'); data=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
def codes(buf,n):
    w=len(buf)-n+1; c=np.zeros(w,np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
rng=np.random.default_rng(0); sample=rng.choice(6926,300,replace=False)
for n in (3,4,5,6,8):
    us=[np.unique(codes(np.asarray(data[offs[i]:offs[i+1]]),n)) for i in sample]
    g,c=np.unique(np.concatenate(us),return_counts=True); df=c/len(sample)
    print(n,'distinct/part',int(np.mean([len(u) for u in us])),'global',len(g),
      'df>=.9',(df>=.9).sum(),'df .5-.9',((df>=.5)&(df<.9)).sum(),'.2-.5',((df>=.2)&(df<.5)).sum(),'.05-.2',((df>=.05)&(df<.2)).sum(),'.01-.05',((df>=.01)&(df<.05)).sum())
    # per-partition entries by df band
    w=dict(zip([0],[0]))
    tot=c.astype(float)
    for lo,hi in ((.9,2),(.5,.9),(.2,.5),(.05,.2),(.01,.05),(0,.01)):
        m=(df>=lo)&(df<hi); print('   band',lo,hi,'avg per part',round(tot[m].sum()/len(sample)))
