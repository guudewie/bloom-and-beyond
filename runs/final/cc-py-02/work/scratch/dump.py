import pyarrow.parquet as pq, numpy as np, glob
out=open('/tmp/parts.bin','wb'); offs=[0]
for f in sorted(glob.glob('/data/theStack/partitions_250kb/python_train/*.parquet')):
    t=pq.read_table(f,columns=['partition_id','file_number','text']).to_pandas()
    for pid,g in t.groupby('partition_id',sort=True):
        b='\n'.join(g['text']).encode()
        out.write(b); offs.append(offs[-1]+len(b))
np.save('/tmp/offs.npy',np.array(offs))
print(len(offs)-1, offs[-1])
