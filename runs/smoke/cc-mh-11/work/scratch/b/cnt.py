import pickle,numpy as np
T=pickle.load(open('scratch/b/train_s.pkl','rb'))
def codes_of(data,n):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
S=len(T)
for n in (3,4,5,6,7,8):
    g,c=np.unique(np.concatenate([np.unique(codes_of(t,n)) for t in T]),return_counts=True);df=c/S
    print(n,len(g),[int(((df>=a)&(df<b)).sum()) for a,b in [(0,.01),(.01,.05),(.05,.2),(.2,.5),(.5,.9),(.9,1.1)]],flush=True)
