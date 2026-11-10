import sys; sys.path.insert(0,'scratch')
from common import *
lens=np.diff(offs); print('len',lens.min(),np.median(lens),lens.max())
for n in [3,4,5,6,8]:
    d=[len(np.unique(grams(part(i),n))) for i in range(0,9423,500)]
    print(n,np.mean(d),np.min(d),np.max(d))
