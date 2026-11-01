TASK
- A partition is about 250 KB of {dataset}: plain UTF-8, the {units} joined with newlines.
- A query is a literal substring, matched exactly and case-sensitively (SQL LIKE '%query%'). Queries are 6, 10 and 16 bytes long, in four groups by how many partitions contain them: absent, rare (at most 1%), medium (1-20%) and common (over 20%). A query is whole UTF-8 characters with no NUL byte and may contain newlines; '%', '_' and '\' are plain bytes.
- Score: of the partitions that could have been skipped for a query, the share actually skipped, averaged equally over the twelve length/group cells, on {partitions:,} partitions and {queries:,} queries. A perfect summary scores 1.000.
- The starting program is the best setting from a grid search on the training partitions over the n-gram length, the number of hash functions and the stop-list threshold: {starting_program}

THE PROGRAM: THREE FUNCTIONS
1. train(partitions) -> bytes runs once. partitions is a one-pass iterator over the UTF-8 bytes of all {partitions:,} partitions, streamed: handle them one at a time and never collect them all. It returns the shared summary, bytes stored once for the whole partition set; b"" if nothing is shared. Limit: {train_seconds} seconds.
2. build(text, shared) -> bytes runs once per partition and returns its summary. It runs {chunk:,} partitions per process, and each process must finish within {child_seconds} seconds.
3. may_contain(summary, query, shared) -> bool runs for every (partition, query) pair and returns False only if the query cannot occur in the partition. All answering together must stay under {answer_seconds:,} seconds of CPU time.
The three run in separate processes, connected only by the bytes they return. build may use only its text and the shared summary; may_contain only its summary, the query and the shared summary. train is optional: a program without it gets b"" and may leave out the shared argument, as build(text) and may_contain(summary, query).

RULES
- Sound: never skip a partition that contains the query. A single wrongly skipped partition makes the program score 0, whatever else it achieves. Soundness is also checked on about {probes:,} extra queries of 1-32 bytes, including multi-byte characters, newlines and runs of spaces, so every query must be answered soundly, not only those of 6, 10 and 16 bytes.
- Budget: every summary may be at most {budget:,} - ceil(len(shared) / {partitions:,}) bytes. {budget_examples}. A larger summary scores 0.
- Use only numpy and the Python standard library in the code. Code is not charged against the budget, so everything learned about the text must come from train() through the shared summary. Do not read or write files, and do not carry data from one partition to the next.

WHY THE STARTING PROGRAM FALLS SHORT
An n-gram filter records which n-grams occur in a partition, and that has two limits:
- Order: it records which n-grams occur, not where or in what order. A partition that has every n-gram of the query at unrelated places cannot be skipped.
- Frequency: n-gram frequencies are very uneven (roughly Zipf). An n-gram that occurs in almost every partition rules nothing out, yet it takes space in every summary, where it raises the false positives of the n-grams that could rule a partition out.
Published systems vary the details of this one design: the filter, the pieces of text it records, its size. A summary does not have to be a membership filter at all. It can store anything about the partition, in any form, that lets may_contain prove a query absent.
