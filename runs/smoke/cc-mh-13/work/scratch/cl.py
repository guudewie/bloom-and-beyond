import pickle,numpy as np
sel,qs,rows=pickle.load(open('scratch/data.pkl','rb'))
def codes(d,N=4):
    b=np.frombuffer(d,dtype=np.uint8);w=len(b)-N+1;c=np.zeros(w,np.uint64)
    for j in range(N): c|=b[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return np.unique(c)
u=[codes(p) for p in sel[:300]]
g,inv,cnt=np.unique(np.concatenate(u),return_inverse=True,return_counts=True)
keep=(cnt<=150)&(cnt>=5)
ids=np.cumsum(keep)-1
M=np.zeros((300,keep.sum()),np.float32);o=0
for i,x in enumerate(u):
    j=inv[o:o+len(x)];o+=len(x);j=j[keep[j]];M[i,ids[j]]=1
M/=np.linalg.norm(M,axis=1,keepdims=True)
S=M@M.T
print('adjacent',np.mean([S[i,i+1] for i in range(299)]),'all',(S.sum()-300)/(300*299))
print('mean best nn',np.mean(np.sort(S,1)[:,-2]))
