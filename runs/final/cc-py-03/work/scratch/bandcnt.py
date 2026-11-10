from common import *
import numpy as np, pickle
S=400
idx=np.arange(0,9423,9423//S)[:S]
EDGES=np.array([0,1,2,4,11,31,101,201,401,601,801,901,951,991,1001])/1000
res={}
for n in (3,4,5,6,7,8,10,12,16):
    us=[np.unique(grams(np.frombuffer(part(i),np.uint8),n) if n<=8 else hgrams(np.frombuffer(part(i),np.uint8),n)) for i in idx]
    G,C=np.unique(np.concatenate(us),return_counts=True)
    p=C/S
    res[n]=np.histogram(p,bins=EDGES-1e-9)[0]
    print(n,res[n].tolist(),flush=True)
pickle.dump(res,open('bandcnt.pkl','wb'))
