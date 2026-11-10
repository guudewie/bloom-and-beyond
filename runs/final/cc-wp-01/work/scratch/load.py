import pyarrow.parquet as pq, numpy as np
t=pq.read_table('/data/wikipedia/partitions_250kb/evolution_wikipedia/part-00000.parquet')
pid=t.column('partition_id').to_numpy()
texts=t.column('text').to_pylist()
import collections
order=[]
parts=collections.OrderedDict()
for p,x in zip(pid,texts):
    parts.setdefault(int(p),[]).append(x)
keys=list(parts.keys())
print(len(keys), keys[:5], keys[-5:], keys==sorted(keys))
blobs=[ "\n".join(parts[k]).encode() for k in keys]
offs=np.zeros(len(blobs)+1,dtype=np.int64); offs[1:]=np.cumsum([len(b) for b in blobs])
open('scratch/all.bin','wb').write(b"".join(blobs))
np.save('scratch/offs.npy',offs)
L=np.diff(offs); print(L.min(),L.mean(),L.max(),offs[-1])
