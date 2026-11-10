import sys, pickle; sys.path.insert(0,'scratch')
from common import *
Q=pickle.load(open('scratch/queries1.pkl','rb'))
U=list(range(0,9423,9))[::3]
g4=np.load('scratch/df4_g.npy'); c4=np.load('scratch/df4_c.npy'); N=942
def df(codes):
    k=np.minimum(np.searchsorted(g4,codes),len(g4)-1); return np.where(g4[k]==codes,c4[k],0)/N
qg=[grams(q[2],4) for q in Q]; allg=np.concatenate(qg); qid=np.repeat(np.arange(len(Q)),[len(x) for x in qg])
pres=np.zeros((len(allg),len(U)),bool)
edges=np.array([0,1e-9,0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.3,0.5,0.7,0.9,0.99,1.01])
cnt=np.zeros((len(U),len(edges)-1))
for j,i in enumerate(U):
    s=np.unique(grams(part(i),4)); k=np.minimum(np.searchsorted(s,allg),len(s)-1); pres[:,j]=s[k]==allg
    cnt[j]=np.histogram(df(s),edges)[0]
vocab=np.histogram(c4/N,edges)[0]
pickle.dump(dict(allg=allg,qid=qid,gdf=df(allg),pres=pres,edges=edges,cnt=cnt,vocab=vocab),open('scratch/sim.pkl','wb'))
print(cnt.mean(0).round(), vocab)
