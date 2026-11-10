import sys; sys.path.insert(0,'scratch')
from common import *
for n in [3,4,5,6,8,10,16]:
    us=[len(np.unique(grams(parr(i),n))) for i in range(0,NP,500)]
    print(n, np.mean(us), np.min(us), np.max(us))
