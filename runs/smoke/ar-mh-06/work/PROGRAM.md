# Partition-summary research

You are an expert in data structures, string algorithms and database systems. You design a partition summary for substring search: a small record of each partition that lets a query engine skip the partitions that cannot contain a query.

You are running your own research: find a summary that scores higher than the starting program. You work alone, in a keep-or-revert loop, until the run is stopped from outside. This file has everything you need.

## What you have

- **The work dir** (your current directory), a git repository of its own:
  - `summary.py`: the program you improve. It starts as the starting program described below.
  - `results.tsv`: your log, one row per attempt.
  - `submissions/`: a copy of every attempt and its full score, written by the submit command.
  - `scratch/`: your own scripts and notes (not tracked by git).
- **The training partitions** at `/data/wikipedia/partitions_250kb/military_history_train`: the 6,926 partitions your program is scored on, as Parquet files with the columns `partition_id`, `page_id` and `text`, one row per article. A partition is the `text` of its rows joined with `\n` in file order; `build` gets the UTF-8 bytes of that. You can study them with Python, NumPy, pyarrow or DuckDB.
- **The queries are not given.** What the task says about them below is all there is, so build summaries that prune any query soundly, not ones tuned to a list.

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
- Frequency: n-gram frequencies are very uneven (roughly Zipf). An n-gram that occurs in almost every partition rules nothing out, yet it takes space in every summary, where it raises the false positives of the n-grams that could rule a partition out.
Published systems vary the details of this one design: the filter, the pieces of text it records, its size. A summary does not have to be a membership filter at all. It can store anything about the partition, in any form, that lets may_contain prove a query absent.

## Submitting

```
python -m methods.autoresearch.submit --note "what this attempt tried"
```

It scores `summary.py` on the training partitions and queries, which takes one to five minutes, mostly `train` and `build`. It prints the verdict, the budget accounting, the time used against the limits and the twelve cells the score averages, saves the attempt under `submissions/`, and prints a row for `results.tsv`. The submit command is your only scorer: every score comes from it.

## The loop

Start by submitting `summary.py` unchanged, to see the loop work and record the starting score. Then repeat:

1. Change `summary.py` with one idea, written out completely rather than surveying several. A flawed but complete program is worth more than an unfinished one: you get feedback and another try.
2. Submit it.
3. Append the printed row to `results.tsv`. If its status is `?`, replace it with `keep` if the score beat the best so far and `discard` if not.
4. Keep: leave `summary.py` as it is. Otherwise: `git restore summary.py`.
5. Commit: `git add -A && git commit -m "<status> <score> <idea>"`.

`results.tsv` has a header and six tab-separated columns:

```
commit	score	pruned	violations	status	description
a1b2c3d	0.4758	0.4371	0	keep	starting program
b2c3d4e	0.4690	0.4300	0	discard	5-grams instead of 4-grams
c3d4e5f	0.0000	1.0000	12	crash	drop rare 4-grams, unsound
```

**NEVER STOP.** Once the loop has begun, do NOT pause to ask whether you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". There is no human to ask: you are autonomous. No one reads your messages during the run; `results.tsv` and the git log are the record, so don't stop to report progress either. The run is stopped from outside, at a moment you aren't told and don't need to plan for. Until then, always start the next attempt, and work as if there were time for many more. If you run out of ideas, think harder about how a summary could prune more partitions: step back and re-evaluate your assumptions, reread this file and your earlier submissions for new angles, combine near-misses, or try a more radical change. The loop runs until it is stopped from outside, period.

**Diversity.** Try diverse approaches; the starting program is a starting point, not a hint about the right direction.

**Time.** A submission that runs longer than 15 minutes has failed: stop it and treat it as a crash.

## Scope

Your world is the work dir, the training partitions at `/data/wikipedia/partitions_250kb/military_history_train`, and the submit command. Write and run any scripts you like in `scratch/`, using Python, NumPy, pyarrow, DuckDB and the standard library; the program you submit uses only NumPy and the standard library, as the task says. Learn about the text from the partitions themselves and about scoring from this file.

Hard limits, which make a run invalid if crossed: read no data other than the training partitions (no query or answer files, no held-out data), use no other Modal function or volume, and use no internet.
