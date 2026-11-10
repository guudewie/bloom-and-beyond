import sys, random, time; sys.path.insert(0,'scratch')
import evalr, exp
from common import *
path=sys.argv[1]; real=len(sys.argv)>2 and sys.argv[2]=='train'
m=evalr.load(path)
t=time.time()
shared=m.train(part(i) for i in range(NP)) if real else m.make_shared(exp.xstats())
print('train',time.time()-t,len(shared))
rng=random.Random(5)
bad=0; tot=0; tb=0
for p in rng.sample(range(NP),150):
    b=part(p); t=time.time(); s=m.build(b,shared); tb+=time.time()-t
    assert len(s)<=6250-(-(-len(shared)//9423)), len(s)
    for _ in range(300):
        L=rng.choice([1,2,3,4,5,6,7,8,9,10,12,16,20,24,32])
        i=rng.randrange(len(b)-L)
        q=b[i:i+L]
        tot+=1
        if not m.may_contain(s,q,shared): bad+=1; print('VIOLATION',p,q)
    # whitespace runs / newlines
    for q in [b' '*k for k in range(1,33)]+[b'\n'*k for k in range(1,5)]+[b'\t'*k for k in range(1,9)]:
        if q in b:
            tot+=1
            if not m.may_contain(s,q,shared): bad+=1; print('VIOLATION',p,q)
print('checked',tot,'bad',bad,'build/part',tb/150)
