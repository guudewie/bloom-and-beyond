import pyarrow.parquet as pq, numpy as np
f=pq.ParquetFile('/data/wikipedia/partitions_250kb/evolution_wikipedia/part-00000.parquet')
parts={}
order=[]
for i in range(f.num_row_groups):
    t=f.read_row_group(i,columns=['partition_id','text']).to_pydict()
    for p,x in zip(t['partition_id'],t['text']):
        if p not in parts: parts[p]=[]; order.append(p)
        parts[p].append(x)
ids=sorted(parts)
print(len(ids), ids[:5], ids[-5:], order[:5])
offs=[0]
with open('scratch/all.bin','wb') as o:
    for p in ids:
        b='\n'.join(parts[p]).encode()
        o.write(b); offs.append(offs[-1]+len(b))
np.save('scratch/offs.npy',np.array(offs))
print(offs[-1]/len(ids))
