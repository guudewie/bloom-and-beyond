import numpy as np, time
from common import *
t=time.time()
sz=np.diff(offs); print('size',sz.min(),np.median(sz),sz.max())
cnt=np.zeros(1<<32,dtype=np.uint16)  # 8GB? no, uint16 -> 8GB. use sampled
