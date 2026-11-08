# Partition-summary research

You design a partition summary for substring search: a small record of each partition that lets a query engine skip the partitions that cannot contain a query. Start from `summary.py` and find the highest-scoring summary you can.

## What you have

- **This directory**, a git repository with `summary.py`. Large data files go in `scratch/`, which git ignores.
- **The training partitions** at `{data_dir}`: the {partitions:,} partitions your program is scored on, as Parquet files with the columns `partition_id`, `page_id` and `text`, one row per {unit}. A partition is the `text` of its rows joined with `\n` in file order; `build` gets the UTF-8 bytes of that.
- **The queries are not given.** The task below says all there is about them.
- **The scorer**:

  ```
  python -m methods.claude_code.submit --note "what this attempt tried" [--program summary.py]
  ```

  It scores a program on the training partitions and queries in one to five minutes and prints the verdict, the budget accounting, the time used against the limits and the twelve cells the score averages. Every submission is kept under `submissions/`, which already holds the starting program's. A submission that runs longer than 15 minutes has failed.

## How the run ends

The run is stopped from outside without warning, possibly during your next step. Its result is the best submission made by then: a better program that sits only in `scratch/`, or was scored only by your own scripts, counts for nothing. A submission costs nothing.

No one reads your messages or answers questions; ending your turn sends you straight back.

{task}

## Hard limits

Any of these makes the run invalid: reading data other than the training partitions, using another Modal function or volume, or using the internet. Your own scripts may use Python, NumPy, pyarrow, DuckDB and the standard library; the submitted program uses only NumPy and the standard library.
