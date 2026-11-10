import sys,importlib.util,numpy as np
from common import *
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
SH=M.train(part(i) for i in range(0,9423,4))
S=M.unpack_shared(SH)
def H(d): d=np.clip(d,1e-9,1-1e-9); return -(d*np.log2(d)+(1-d)*np.log2(1-d))
tot=[];ent=[];ent2=[]
# train densities per group: estimate on 60 partitions
G=[]
for i in range(5,9423,150):
    s=M.build(part(i),SH); r=M._decode_summary(s,S)
    gb=np.unpackbits(np.frombuffer(r[0],np.uint8),bitorder='little')[:S['ng']]
    G.append(gb); tot.append(r[1]*8)
G=np.array(G); dg=G.mean(0)
b0=0
for gb in G:
    e=0;e2=0;b0=0
    for b1 in S['blocks']:
        blk=gb[b0:b1]; e+=len(blk)*H(blk.mean()); e2+=(-np.log2(np.where(blk,np.clip(dg[b0:b1],.01,.99),1-np.clip(dg[b0:b1],.01,.99)))).sum(); b0=b1
    ent.append(e); ent2.append(e2)
print('actual bits',np.mean(tot),'block-entropy',np.mean(ent),'per-group-model',np.mean(ent2))
