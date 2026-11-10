import sys,importlib.util,json,os,glob,hashlib; sys.path.insert(0,'scratch')
from common import *
prog=sys.argv[1]; cfg=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
spec=importlib.util.spec_from_file_location('m',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for k,v in cfg.items(): setattr(m,k,tuple(v) if isinstance(v,list) else v)
ck='scratch/sh_'+hashlib.md5((os.path.basename(prog)+json.dumps({k:v for k,v in cfg.items() if k not in ('CLASS_FRAC',)},sort_keys=True)+os.environ.get('CSTEP','35')).encode()).hexdigest()
shared=open(ck,'rb').read()
info=m._parse(shared); d=info['d']
print('sizes',d.sizes, 'shared',len(shared))
nl=len(d.sizes); NB=m.NB
tot=np.zeros(nl); bl=[]
P=list(range(0,6926,250))
for i in P:
    s=m.build(part(i),shared)
    buf=np.frombuffer(part(i),dtype=np.uint8)
    pres=d.presence(buf)
    for l in range(nl):
        cand=d.candidates(pres,l)
        for b in range(NB):
            mem=info['members'][l][b]; mem=mem[cand[mem]]; p=pres[l][mem]
            npres=int(p.sum()); idx=np.flatnonzero(p) if npres<=len(p)-npres else np.flatnonzero(~p)
            if len(idx):
                g=np.diff(np.r_[-1,idx])-1; k=m._best_k(g); tot[l]+=len(m._rice_bits(g,k))
    hl=4*nl*NB; el=int.from_bytes(s[hl:hl+2],'little')
    c4=np.unique(codes(part(i),4)); nd=(m._find(d.codes4,c4)<0).sum()
    bl.append((el,len(s)-el,nd))
print('bits per level',[int(x/len(P)) for x in tot])
print('exact bytes, rest bytes, bloom items',np.mean(bl,0))
