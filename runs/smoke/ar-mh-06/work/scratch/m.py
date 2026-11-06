import sys,glob
sys.path.insert(0,'..')
import pyarrow.parquet as pq, numpy as np, summary as S
f=sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet'))[:3]
parts=[]
for x in f:
    t=pq.read_table(x).to_pandas()
    for pid,g in t.groupby('partition_id'): parts.append("\n".join(g.text).encode())
parts=parts[:150]
sh=S.train(iter(parts))
v,vb,bl=S.layout(sh)
print(v,vb,bl,len(sh))
for p in parts[:3]:
    s=S.build(p,sh); a=np.unpackbits(np.frombuffer(s,np.uint8),bitorder='little')
    print(a[:v].mean(), a[vb*8:].mean(), len(np.unique(S.codes_of(p))))
