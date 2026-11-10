import sys, pickle; sys.path.insert(0,'scratch')
from common import *
corpus_ids,cells=pickle.load(open('scratch/queries.pkl','rb'))
Q=[]; cell=[]
for k,qs in sorted(cells.items()):
    for q,_ in qs: Q.append(q); cell.append(k)
T=np.zeros((len(Q),len(corpus_ids)),bool)
for j,i in enumerate(corpus_ids):
    t=part(i)
    T[:,j]=[q in t for q in Q]
pickle.dump((corpus_ids,Q,cell,T),open('scratch/truth.pkl','wb'))
print(T.mean(1)[:5])
