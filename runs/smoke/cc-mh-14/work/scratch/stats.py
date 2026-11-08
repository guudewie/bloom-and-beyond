import numpy as np, sys
sys.path.insert(0,'scratch'); from load import load
P=load()
def codes(b,n):
    a=np.frombuffer(b,np.uint8).astype(np.uint64); w=len(a)-n+1
    c=np.zeros(w,np.uint64)
    for j in range(n): c=c*np.uint64(257)+a[j:j+w]  # wrap ok
    return c
S=P[::10]
for n in [3,4,5,6,8,10,12,16]:
    us=[np.unique(codes(b,n)) for b in S]
    sizes=np.array([len(u) for u in us])
    g,c=np.unique(np.concatenate(us),return_counts=True)
    N=len(S)
    # per-partition gram counts by df bucket
    bins=[0,1,2,7,35,140,350,630,700]
    h=np.histogram(c,bins=bins+[10**9])[0]
    # occurrences weighted
    occ=np.histogram(c,bins=bins+[10**9],weights=c)[0]/N
    print(n,'distinct/part mean',sizes.mean().round(), 'distinct total',len(g))
    print('   df-bins',bins,'\n   #grams',h,'\n   per-part',occ.round())
