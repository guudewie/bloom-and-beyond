import pickle,numpy as np,importlib.util,glob,hashlib
def load(p):
    spec=importlib.util.spec_from_file_location(p[:-3],p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
ev=pickle.load(open('ev.pkl','rb')); Q,truth=pickle.load(open('queries.pkl','rb'))
def sh(p):
    src=open(p,'rb').read(); return open(f"shared_{hashlib.md5(src.split(b'def build')[0]).hexdigest()[:10]}.bin",'rb').read()
m2,m3=load('v2.py'),load('v3.py'); s2,s3=sh('v2.py'),sh('v3.py')
sz,keys=m2.parse_shared(s2); print('v2 dict',sz.sum())
segs,kmap=m3._shared_info(s3); print('v3 segs',segs, sum(s for *_,s in segs))
km2=m2._shared_info(s2)[1]
for q in Q[(16,'common')][:10]:
    print(q, len(m2._query(q,km2)[0]), len(m3._query(q,kmap)[0]))
S2=[m2.build(t,s2) for t in ev[:60]]; S3=[m3.build(t,s3) for t in ev[:60]]
for q in Q[(16,'common')][:30]:
    a2=[m2.may_contain(s,q,s2) for s in S2]; a3=[m3.may_contain(s,q,s3) for s in S3]
    if a2!=a3:
        j=[i for i in range(60) if a2[i]!=a3[i]][0]
        d2=m2._decode(S2[j],m2._shared_info(s2)[0])[0]; d3=m3._decode(S3[j],segs)[0]
        print(q, sum(a2),sum(a3), j, q in ev[j], len(d2), len(d3), d2==d3)
        print(m2._query(q,km2)[0], m3._query(q,kmap)[0])
        break
