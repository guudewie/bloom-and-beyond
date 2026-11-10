import sys; sys.path.insert(0,'scratch')
from common import *
def codes(b,n):
    buf=np.frombuffer(b,dtype=np.uint8); w=len(buf)-n+1
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
S=range(0,9423,10)
for n in (3,4,5,6,8):
    us=[np.unique(codes(part(i),n)) for i in S]
    sizes=np.array([len(u) for u in us])
    g,c=np.unique(np.concatenate(us),return_counts=True)
    df=c/len(us)
    # per-partition count by df bin
    bins=[0,0.001,0.01,0.05,0.2,0.5,0.99,1.01]
    h=np.histogram(df,bins=bins,weights=c)[0]/len(us)
    print(n,'distinct/part mean',sizes.mean(),'median',np.median(sizes),'global',len(g))
    print('  per-part by df bin',dict(zip(bins[1:],h.round(0))))
    print('  #grams by df bin',dict(zip(bins[1:],np.histogram(df,bins=bins)[0])))
