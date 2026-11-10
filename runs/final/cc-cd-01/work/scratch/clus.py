import sys, pickle; sys.path.insert(0,'scratch')
from common import *
import v3 as m
sh=pickle.load(open('scratch/sh_v3.pkl','rb')); S=m.get_shared(sh)
rng=np.random.default_rng(0)
idx=rng.choice(9423,1000,replace=False)
X=np.array([m.present_of(part(i),S) for i in idx])
pickle.dump((idx,X),open('scratch/X.pkl','wb'))
