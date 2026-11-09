import numpy as np
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
M=np.uint64(0x9E3779B97F4A7C15)
def hs(b,n):
    w=len(b)-n+1; c=np.zeros(w,np.uint64)
    for j in range(n): c=(c^b[j:j+w].astype(np.uint64))*M; c^=c>>np.uint64(29)
    return c
idx=np.arange(0,6926,20); L=len(idx)
for n in [6,10,16]:
    allg=[];allc=[]
    for i in idx:
        h=hs(np.asarray(d[offs[i]:offs[i+1]]),n)
        u,c=np.unique(h,return_counts=True); allg.append(u); allc.append(c)
    g=np.concatenate(allg); oc=np.concatenate(allc)
    o=np.argsort(g,kind='stable'); g=g[o]; oc=oc[o]
    st=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]])
    df=np.diff(np.r_[st,len(g)])/L; occ=np.add.reduceat(oc,st)
    tot=occ.sum()
    for lo,hi in [(0,0.01),(0.01,0.05),(0.05,0.2),(0.2,0.5),(0.5,0.9),(0.9,1.1)]:
        m=(df>lo)&(df<=hi) if lo>0 else (df<=0.01)
        print(n,(lo,hi),'distinct',m.sum(),'pos-share %.3f'%(occ[m].sum()/tot), 'present/part %.0f'%(df[m].sum()))
