import sys;sys.path.insert(0,'.')
import numpy as np,glob,pyarrow.parquet as pq
import summary as S
files=sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet'))
parts=[]
for f in files[:12]:
    t=pq.read_table(f).to_pandas()
    for pid,g in t.groupby('partition_id'): parts.append("\n".join(g.text).encode())
parts=parts[::2][:300]
u=[np.unique(S.codes_of(p)) for p in parts]
g,c=np.unique(np.concatenate(u),return_counts=True)
print(len(parts),len(g))
o=np.argsort(-c)
df=c/len(parts)
for th in (.9,.5,.2,.1,.05,.02,.01,.004):print(th,(df>=th).sum(), np.mean([ (np.isin(x,g[df<th])).sum() for x in u[:30]]))
