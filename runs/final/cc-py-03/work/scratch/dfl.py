from common import *
import numpy as np, sys
S=int(sys.argv[1])
idx=np.arange(0,9423,9423//S)[:S]
M=np.uint64(0x9E3779B97F4A7C15)
def hgrams(buf,n):
    w=len(buf)-n+1
    h=np.zeros(w,dtype=np.uint64)
    for j in range(n):
        h=(h*np.uint64(1099511628211)) ^ buf[j:j+w].astype(np.uint64)
        h=h*M
    return h
if __name__=="__main__":
 for n in (6,8,10,12,16):
     us=[np.unique(hgrams(np.frombuffer(part(i),np.uint8),n)) for i in idx]
     g,c=np.unique(np.concatenate(us),return_counts=True)
     p=c/S
     print(n,'distinct',len(g),'per part',np.mean([len(u) for u in us]), [(t,int((p>=t).sum()), round(float(c[p>=t].sum()/S))) for t in (0.01,0.05,0.1,0.2,0.5,0.9)])
