import pyarrow.parquet as pq, numpy as np, glob
files=sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet'))
parts={}
for f in files:
    t=pq.read_table(f).to_pandas()
    for pid,g in t.groupby('partition_id',sort=False):
        parts[pid]='\n'.join(g['text']).encode()
keys=sorted(parts)
offs=np.zeros(len(keys)+1,np.int64)
with open('scratch/all.bin','wb') as fo:
    for i,k in enumerate(keys):
        fo.write(parts[k]); offs[i+1]=offs[i]+len(parts[k])
np.save('scratch/offs.npy',offs)
print(len(keys),offs[-1], np.diff(offs).min(), np.diff(offs).max())
