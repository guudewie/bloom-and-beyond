import sys, json, re, os, pickle, importlib.util, hashlib
sys.path.insert(0,'scratch')
import ev
from common import part
path=sys.argv[1]; confs=json.loads(sys.argv[2]); nev=int(sys.argv[3]) if len(sys.argv)>3 else 400
src=open(path).read()
for c in confs:
    s=src
    for k,v in c.items():
        s,nsub=re.subn(rf'^{k} = .*$', f'{k} = {v}', s, count=1, flags=re.M)
        assert nsub==1,k
    fn=f'scratch/_t{os.getpid()}.py'
    open(fn,'w').write(s)
    spec=importlib.util.spec_from_file_location('m',fn); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if hasattr(m,'count'):
        key=hashlib.md5(repr((m.LEVELS,m.STEP,m.KEEP,m.MINCOUNT,getattr(m,'CACHE_TAG',''))).encode()).hexdigest()[:10]
        cf=f'scratch/cache_{key}.pkl'
        if os.path.exists(cf): st=pickle.load(open(cf,'rb'))
        else:
            st=m.count(part(i) for i in range(9423)); pickle.dump(st,open(cf,'wb'))
        m.train=lambda parts, st=st, m=m: m.finish(*st)
    print(c, flush=True); ev.run(m,1,nev); sys.stdout.flush()
