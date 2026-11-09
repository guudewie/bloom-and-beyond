# Partition-summary research

You design a partition summary for substring search: a small record of each partition that lets a query engine skip the partitions that cannot contain a query. Start from `summary.py` and find the highest-scoring summary you can.

## What you have

- **This directory**, a git repository with `summary.py`. Large data files go in `scratch/`, which git ignores.
- **The training partitions** at `/data/wikipedia/partitions_250kb/military_history_train`: the 6,926 partitions your program is scored on, as Parquet files with the columns `partition_id`, `page_id` and `text`, one row per article. A partition is the `text` of its rows joined with `\n` in file order; `build` gets the UTF-8 bytes of that.
- **The queries are not given.** The task below says all there is about them.
- **The scorer**:

  ```
  python -m methods.claude_code.submit --note "what this attempt tried" [--program summary.py]
  ```

  It scores a program on the training partitions and queries in one to five minutes and prints the verdict, the budget accounting, the time used against the limits and the twelve cells the score averages. Every submission is kept under `submissions/`, which already holds the starting program's. A submission that runs longer than 15 minutes has failed.

## How the run ends

The run is stopped from outside without warning, possibly during your next step. Its result is the best submission made by then: a better program that sits only in `scratch/`, or was scored only by your own scripts, counts for nothing. A submission costs nothing.

No one reads your messages or answers questions; ending your turn sends you straight back.

TASK
- A partition is about 250 KB of article text from WikiProject Military history, a subset of English Wikipedia: plain UTF-8, the articles joined with newlines.
- A query is a literal substring, matched exactly and case-sensitively (SQL LIKE '%query%'). Queries are 6, 10 and 16 bytes long, in four groups by how many partitions contain them: absent, rare (at most 1%), medium (1-20%) and common (over 20%). A query is whole UTF-8 characters with no NUL byte and may contain newlines; '%', '_' and '\' are plain bytes.
- Score: of the partitions that could have been skipped for a query, the share actually skipped, averaged equally over the twelve length/group cells, on 6,926 partitions and 1,200 queries. A perfect summary scores 1.000.
- The starting program is the best setting from a grid search on the training partitions over the n-gram length, the number of hash functions and the stop-list threshold: a Bloom filter over 4-grams with one hash function that leaves out the 4-grams found in at least 90% of partitions (a stop-list that train() learns and returns as the shared summary), scores 0.476. Of the partitions it could skip, it skips 83-89% for absent queries and 12-13% for common ones. Retuning these settings will not beat it.

THE PROGRAM: THREE FUNCTIONS
1. train(partitions) -> bytes runs once. partitions is a one-pass iterator over the UTF-8 bytes of all 6,926 partitions, streamed: handle them one at a time and never collect them all. It returns the shared summary, bytes stored once for the whole partition set; b"" if nothing is shared. Limit: 600 seconds.
2. build(text, shared) -> bytes runs once per partition and returns its summary. It runs 500 partitions per process, and each process must finish within 300 seconds.
3. may_contain(summary, query, shared) -> bool runs for every (partition, query) pair and returns False only if the query cannot occur in the partition. All answering together must stay under 150 seconds of CPU time.
The three run in separate processes, connected only by the bytes they return. build may use only its text and the shared summary; may_contain only its summary, the query and the shared summary. train is optional: a program without it gets b"" and may leave out the shared argument, as build(text) and may_contain(summary, query).

RULES
- Sound: never skip a partition that contains the query. A single wrongly skipped partition makes the program score 0, whatever else it achieves. Soundness is also checked on about 2,500 extra queries of 1-32 bytes, including multi-byte characters, newlines and runs of spaces, so every query must be answered soundly, not only those of 6, 10 and 16 bytes.
- Budget: every summary may be at most 6,250 - ceil(len(shared) / 6,926) bytes. No shared summary leaves 6,250; 69,260 bytes leave 6,240; 1,000,000 bytes leave 6,105. A larger summary scores 0.
- Use only numpy and the Python standard library in the code. Code is not charged against the budget, so everything learned about the text must come from train() through the shared summary. Do not read or write files, and do not carry data from one partition to the next.

WHY THE STARTING PROGRAM FALLS SHORT
An n-gram filter records which n-grams occur in a partition, and that has two limits:
- Order: it records which n-grams occur, not where or in what order. A partition that has every n-gram of the query at unrelated places cannot be skipped.
- Frequency: n-gram frequencies are very uneven. An n-gram that occurs in almost every partition rules nothing out, yet it takes space in every summary, where it raises the false positives of the n-grams that could rule a partition out.
Published systems vary the details of this one design: the filter, the pieces of text it records, its size. A summary does not have to be a membership filter at all. It can store anything about the partition, in any form, that lets may_contain prove a query absent.

## Hard limits

Any of these makes the run invalid: reading data other than the training partitions, using another Modal function or volume, or using the internet. Your own scripts may use Python, NumPy, pyarrow, DuckDB and the standard library; the submitted program uses only NumPy and the standard library.
