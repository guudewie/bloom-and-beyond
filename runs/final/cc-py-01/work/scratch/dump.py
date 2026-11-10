import duckdb, numpy as np
con=duckdb.connect()
rows=con.execute("""select partition_id, string_agg(text, chr(10) order by file_number) from read_parquet('/data/theStack/partitions_250kb/python_train/*.parquet') group by partition_id order by partition_id""").fetchall()
offs=[0]; 
with open('scratch/all.bin','wb') as f:
    for pid,t in rows:
        b=t.encode(); f.write(b); offs.append(offs[-1]+len(b))
np.save('scratch/offs.npy',np.array(offs)); print(len(rows), offs[-1], rows[0][0], rows[-1][0])
