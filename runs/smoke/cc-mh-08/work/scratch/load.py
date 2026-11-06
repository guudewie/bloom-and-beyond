import pyarrow.parquet as pq,glob
def parts(step=1,off=0):
    i=0
    for f in sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet')):
        t=pq.read_table(f).to_pandas()
        for pid,g in t.groupby('partition_id',sort=False):
            if i%step==off: yield "\n".join(g.text).encode()
            i+=1
