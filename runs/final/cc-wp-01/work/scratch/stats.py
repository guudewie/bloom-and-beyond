import sys; sys.path.insert(0,'scratch')
from common import *
for n in (3,4,5,6,8):
    d=[len(np.unique(codes(part(i),n))) for i in range(0,6926,500)]
    print(n, np.mean(d))
