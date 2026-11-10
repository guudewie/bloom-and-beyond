# local query set: eval subset E (1000 partitions); present queries sampled by position from E partitions,
# absent queries sampled from non-E partitions and verified absent in E.
from common import *
import numpy as np, pickle
from multiprocessing import Pool
E=np.arange(3,9423,9)[:1000]
texts=None
def init():
    global texts
    texts=[part(i) for i in E]
def df(q):
    return sum(1 for t in texts if q in t)
def charok(b,s,n):
    # start and end at char boundaries
    if s>0 and (b[s]&0xC0)==0x80: return False
    e=s+n
    if e>len(b): return False
    if e<len(b) and (b[e]&0xC0)==0x80: return False
    q=b[s:e]
    return b'\x00' not in q
def sample(seed):
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(300):
        n=int(rng.choice([6,10,16]))
        absent = rng.random()<0.35
        if absent:
            src=int(rng.integers(0,9423))
            while src in Eset: src=int(rng.integers(0,9423))
        else:
            src=int(E[rng.integers(0,len(E))])
        b=part(src)
        s=int(rng.integers(0,len(b)-n))
        if not charok(b,s,n): continue
        q=b[s:s+n]
        out.append((n,q,df(q)))
    return out
Eset=set(E.tolist())
if __name__=='__main__':
    with Pool(5,initializer=init) as p:
        res=[]
        for r in p.imap_unordered(sample,range(200)):
            res+=r
            pickle.dump(res,open('qraw.pkl','wb'))
            print(len(res),flush=True)
