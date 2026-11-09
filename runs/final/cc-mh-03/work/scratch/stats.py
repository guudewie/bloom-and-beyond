from load import partitions
import numpy as np
def codes(t,n):
    b=np.frombuffer(t,np.uint8); w=len(b)-n+1
    c=np.zeros(w,np.uint64)
    for j in range(n): c|=b[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
if __name__=="__main__":
  pass
S={n:[] for n in (3,4,5,6,8)}
sub=[]
for i,(p,t) in enumerate(partitions()):
    if i%20: continue
    sub.append(t)
    for n in S: S[n].append(np.unique(codes(t,n)))
import pickle; pickle.dump(sub,open('sub20.pkl','wb'))
for n in S:
    sz=[len(x) for x in S[n]]
    g,c=np.unique(np.concatenate(S[n]),return_counts=True)
    df=c/len(S[n])
    # per-partition: how many grams fall in df buckets
    allc=np.concatenate(S[n]); d=df[np.searchsorted(g,allc)]
    bins=[0,0.01,0.05,0.2,0.5,0.9,1.01]
    h=np.histogram(d,bins)[0]/len(S[n])
    print(n,'distinct/part',np.mean(sz),'global distinct',len(g),'per-part by df',dict(zip(bins[1:],h.round(0))))
