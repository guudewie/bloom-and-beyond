import numpy as np
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
def grams(b,n):
    w=len(b)-n+1; c=np.zeros(w,np.uint64)
    for j in range(n): c=c*np.uint64(1099511628211)+b[j:j+w].astype(np.uint64)  # hash-ish
    return np.unique(c)
idx=np.arange(0,6926,10)
for n in [3,4,5,6,8]:
    s=[grams(np.asarray(d[offs[i]:offs[i+1]]),n) for i in idx]
    g,c=np.unique(np.concatenate(s),return_counts=True)
    L=len(idx); per=np.mean([len(x) for x in s])
    f=c/L
    # per partition, number of grams by df bucket
    bk=[0,0.01,0.05,0.2,0.5,0.9,1.01]
    h=np.histogram(f,bins=bk,weights=c)[0]/L
    print(n,'distinct/part',int(per),'total distinct',len(g),'per-part by df',dict(zip(bk[1:],h.astype(int))))
