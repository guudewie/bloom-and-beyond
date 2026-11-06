import sys;sys.path.insert(0,'scratch')
import d1
from d1 import *
import numpy as np
orig=d1.run
def run2(T0,center,V,B=50000):
    global g
    stop=g[df>=T0]
    cand=np.where(df<T0)[0]
    cand=cand[np.argsort(np.abs(np.log(df[cand]/center)),kind='stable')][:V]
    return cand
