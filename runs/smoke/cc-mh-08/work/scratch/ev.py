import sys,random,importlib.util,pickle,os,numpy as np
from load import parts
def mkq():
    if os.path.exists('q.pkl'): return pickle.load(open('q.pkl','rb'))
    P=list(parts(10)); random.seed(1); Q=[]
    for L in (6,10,16):
        for _ in range(150):
            p=random.choice(P); i=random.randrange(len(p)-L)
            Q.append(p[i:i+L])
        for _ in range(150):
            a=random.choice(P);b=random.choice(P);i=random.randrange(len(a)-L);j=random.randrange(len(b)-L);h=L//2
            Q.append(a[i:i+h]+b[j:j+L-h])
    Q=[q for q in Q if b'\x00' not in q]
    try: [q.decode() for q in Q]
    except: Q=[q for q in Q if (lambda q:(q.decode('utf8','strict') and True))(q)] if False else Q
    Q2=[]
    for q in Q:
        try: q.decode(); Q2.append(q)
        except: pass
    cont=np.array([[q in p for p in P] for q in Q2])
    pickle.dump((P,Q2,cont),open('q.pkl','wb')); return P,Q2,cont
def run(path):
    spec=importlib.util.spec_from_file_location('m',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    P,Q,cont=mkq()
    sh=m.train(iter(P)) if hasattr(m,'train') else b''
    S=[m.build(p,sh) for p in P]
    print('maxsum',max(map(len,S)),'shared',len(sh))
    res={}
    for qi,q in enumerate(Q):
        df=cont[qi].mean(); g='abs' if df==0 else 'rare' if df<=.01 else 'med' if df<=.2 else 'com'
        neg=np.where(~cont[qi])[0]
        if len(neg)==0: continue
        ans=np.array([m.may_contain(S[i],q,sh) for i in range(len(P))])
        assert not (~ans & cont[qi]).any(),'UNSOUND'
        res.setdefault((g,len(q)),[]).append((~ans[neg]).mean())
    for k in sorted(res): print(k,len(res[k]),round(np.mean(res[k]),3))
    print('score',np.mean([np.mean(v) for v in res.values()]))
run(sys.argv[1])
