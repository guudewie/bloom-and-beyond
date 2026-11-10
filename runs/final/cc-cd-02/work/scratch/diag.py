import sys; sys.path.insert(0,'scratch')
import numpy as np, exp, evalr
from common import *
def diag(path, **params):
    m=evalr.load(path)
    for k,v in params.items(): setattr(m,k,v)
    shared=m.make_shared(exp.xstats())
    p=m._parse(shared)
    m._DIAG=[]
    old=m.np.packbits
    lens=[]
    for i in range(0,NP,97):
        arr=np.frombuffer(part(i),np.uint8)
        # replicate build to get full length
        orig_bb=p['budget_bits']; p['budget_bits']=10**9
        s=m.build(part(i),shared); p['budget_bits']=orig_bb
        lens.append(len(s)*8)
    lens=np.array(lens)
    print(params,'budget',p['budget_bits'],'fixed',p['nd4']+m.BLOOM_BITS,'levels',[len(g) for _,g in p['levels']],'len pct',np.percentile(lens,[10,50,90]).astype(int),'over',(lens>p['budget_bits']).mean())
if __name__=='__main__':
    import ast
    diag(sys.argv[1], **{k:ast.literal_eval(v) for k,v in (a.split('=',1) for a in sys.argv[2:])})
