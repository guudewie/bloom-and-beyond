import sys,pickle; sys.path.insert(0,'scratch')
from common import *
cells=pickle.load(open('scratch/queries.pkl','rb'))
EV=list(range(0,6926,7)); P=[part(i) for i in EV]
qs=[q for k in sorted(cells) for q in cells[k]]
# extra soundness probes: random substrings of length 1..32 from eval partitions
import random; rng=random.Random(5)
probes=[]
for _ in range(600):
    t=P[rng.randrange(len(P))]; L=rng.randint(1,32); s=rng.randrange(len(t)-L); probes.append(t[s:s+L])
probes += [b'  ', b'   ', b'\n', b'\n\n', b' \n', 'é'.encode(), '–'.encode(), b'a', b'the']
allq=qs+probes
T=np.array([[q in p for p in P] for q in allq],dtype=bool)
pickle.dump((cells,allq,T,len(qs)),open('scratch/truth.pkl','wb'))
