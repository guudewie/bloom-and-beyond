import numpy as np, time
offs=np.load('scratch/offs.npy'); mm=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
S=list(range(0,6926,20))
def codes(buf,n):
    w=len(buf)-n+1; c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
sizes=offs[1:]-offs[:-1]; print('sizes',sizes.min(),np.median(sizes),sizes.max())
for n in (3,4,5,6,8):
    t0=time.time()
    us=[np.unique(codes(np.asarray(mm[offs[i]:offs[i+1]]),n)) for i in S]
    g,c=np.unique(np.concatenate(us),return_counts=True)
    df=c/len(S)
    print('n',n,'avg distinct/part',np.mean([len(u) for u in us]),'vocab',len(g))
    # per-partition present count by df class
    edges=[0,0.003,0.01,0.03,0.1,0.2,0.5,0.8,0.95,1.01]
    h=np.histogram(df,edges)[0]
    pres=np.histogram(df,edges,weights=c)[0]/len(S)
    for a,b,x,y in zip(edges[:-1],edges[1:],h,pres): print('  df[%.3f,%.3f) vocab %8d present/part %8.0f'%(a,b,x,y))
    print(time.time()-t0)
