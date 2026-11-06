import pyarrow.parquet as pq, glob
D='/data/wikipedia/partitions_250kb/military_history_train'
def partitions():
    for f in sorted(glob.glob(D+'/*.parquet')):
        t=pq.read_table(f).to_pandas()
        for pid,g in t.groupby('partition_id',sort=False):
            yield '\n'.join(g['text']).encode()
