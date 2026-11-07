import pickle,numpy as np
sel,qs,rows=pickle.load(open('scratch/data.pkl','rb'))
sel=sel[:500]
def codes(d,N):
    b=np.frombuffer(d,dtype=np.uint8);w=len(b)-N+1;c=np.zeros(w,np.uint64)
    for j in range(N): c|=b[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return np.unique(c)
for N in (5,6):
    u=[codes(p,N) for p in sel]
    g,inv,cnt=np.unique(np.concatenate(u),return_inverse=True,return_counts=True)
    per=cnt[inv[:len(u[0])]]  # df for first partition's grams
    for lo,hi in [(1,1),(2,3),(4,10),(11,50),(51,250),(251,500)]:
        print(N,lo,hi,((per>=lo)&(per<=hi)).sum(), 'globalgrams',((cnt>=lo)&(cnt<=hi)).sum())
