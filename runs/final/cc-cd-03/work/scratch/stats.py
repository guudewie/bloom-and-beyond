import numpy as np, time
offs=np.load('scratch/offs.npy'); data=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
def codes(buf,N):
    w=len(buf)-N+1; c=np.zeros(w,np.uint64)
    for j in range(N): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
t=time.time()
idx=range(0,9423,10)
for N in (3,4,5,6,8):
    us=[];cnt=[]
    for i in idx:
        u=np.unique(codes(np.asarray(data[offs[i]:offs[i+1]]),N)); us.append(u); cnt.append(len(u))
    g,c=np.unique(np.concatenate(us),return_counts=True)
    n=len(idx); cnt=np.array(cnt)
    print(N,'distinct/part mean %.0f med %.0f p90 %.0f'%(cnt.mean(),np.median(cnt),np.percentile(cnt,90)),'universe',len(g))
    for th in (0.01,0.05,0.2,0.5,0.9,0.99):
        sel=c>=th*n
        print('  df>=%.2f: grams %d, avg per-part occurrences %.0f'%(th,sel.sum(),c[sel].sum()/n))
    print(time.time()-t)
