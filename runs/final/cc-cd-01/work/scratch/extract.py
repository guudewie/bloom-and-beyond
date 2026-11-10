import pyarrow.parquet as pq, numpy as np, duckdb
con=duckdb.connect()
t=con.execute("select partition_id, list(text order by file_number) from '/data/theStack/partitions_250kb/evolution_code/part-00000.parquet' group by partition_id order by partition_id").fetchall()
offs=[0]
with open('scratch/all.bin','wb') as f:
    for pid,texts in t:
        b='\n'.join(texts).encode()
        f.write(b); offs.append(offs[-1]+len(b))
np.save('scratch/offs.npy',np.array(offs,dtype=np.int64))
print(len(t), offs[-1])
