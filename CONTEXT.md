# Partition summaries for substring search

This thesis tests three things:
- whether LLM-driven search finds per-partition summaries that prune more partitions for substring queries than an n-gram filter at the same budget;
- how a coding agent compares with population-based evolution as a function of search cost;
- whether searching on a narrow subset helps.

## Language

### Data

**Article**:
One Wikipedia article's plain text, identified by its `page_id`.
_Avoid_: page, document, row

**Dataset**:
A body of text the experiments run on: Wikipedia with its Military history subset, and code (The Stack v3) with its Python subset.
_Avoid_: corpus, collection

**Subset**:
A dataset that is a narrow part of another, such as Military history within Wikipedia or Python within code.
_Avoid_: category, domain, slice

**Arm**:
One side of the RQ3 comparison. The general arm searches on the full dataset, the specialized arm on its subset.
_Avoid_: condition, variant

**Split**:
The fixed per-article assignment to training or held-out.
_Avoid_: fold

**Training**:
The articles, partitions and queries that tuning and evolution may use.
_Avoid_: fitness data, train set

**Held-out**:
The articles and partitions used only for reported results. Their queries are test queries.
_Avoid_: test data, validation set

**Partition**:
A contiguous group of articles, cut by text size, that is either pruned or scanned as a whole.
_Avoid_: block, chunk, row group, micro-partition

**Partition set**:
All partitions of one dataset and split, or a sample copied from them.
_Avoid_: table, shard

**Dev sample**:
A small partition set copied from training, used for building and debugging and never reported.
_Avoid_: toy set, test sample

**Evolution sample**:
The Wikipedia training partitions the general arm searches on, as many as the specialized arm has.
_Avoid_: fitness set

### Queries

**Query**:
A literal pattern searched with `LIKE '%pattern%'`, matched exactly and case-sensitively. Its text is the pattern.
_Avoid_: keyword, search term

**Workload**:
The queries of one dataset and split, together with their correct answers.
_Avoid_: benchmark, query set

**Correct answers**:
For each query, the partitions that contain it.
_Avoid_: ground truth, oracle labels

**Selectivity**:
The number of partitions in a partition set that contain a query.
_Avoid_: frequency, hit count

**Selectivity group**:
Absent, rare, medium or common, assigned by selectivity as a share of the partition set.
_Avoid_: stratum, bucket

**Absent query**:
A query contained in no partition of its set, made by changing one byte of a real pattern.
_Avoid_: negative query, miss

**Probe**:
Extra queries in a wider range of lengths and bytes, with their correct answers on a few partitions, used only to catch unsound summaries and never for fitness.
_Avoid_: canary, soundness set

**Sampling rule B**:
Pick an article uniformly at random, then a position uniformly inside it. Rule A, the Pizza&Chili standard, picks a uniform position in the whole text instead.
_Avoid_: uniform sampling

### Summaries and pruning

**Summary**:
The bytes kept for one partition to decide whether it may contain a query.
_Avoid_: index, statistic, metadata

**Shared summary**:
The bytes kept once for a whole partition set, learned from training partitions and read together with every partition's summary. Optional; empty when a summary has none.
_Avoid_: shared state, global table, learned index, model

**Metadata budget**:
The maximum size of one partition's summary plus its share of the shared summary: 6,250 bytes, with the shared summary spread over the arm's training partitions (6,926 for Wikipedia and Military history, 9,423 for code and Python). Code may say `budget` where the bytes make it clear.
_Avoid_: metadata size, index size, budget on its own

**Prune**:
To skip a partition because its summary shows the query cannot occur in it.
_Avoid_: filter out, eliminate

**Sound**:
Never pruning a partition that contains the query.
_Avoid_: correct, safe, lossless

**Pruning ratio**:
The share of a partition set's partitions that a summary prunes for a query, averaged over a workload.
_Avoid_: pruning effectiveness, skip rate

**Pruning potential**:
The pruning ratio of a perfect summary: the share of partitions that do not contain the query.
_Avoid_: oracle, best possible pruning, perfect pruning

**Baseline**:
The n-gram Bloom filter tuned by grid search for each arm within the budget. Its stop-list is empty where no list scores higher on training. It is also the seed both methods start from. The tuned Bloom filter without a stop-list is reported for context on arms where it isn't the baseline.
_Avoid_: reference filter, default

**Candidate**:
One summary program produced during a search.
_Avoid_: individual, solution

**Fitness**:
A candidate's score on training partitions and training queries.
_Avoid_: reward, performance

**Method**:
One way of searching for candidates. The thesis compares ShinkaEvolve (`sh`), population-based evolution, with Claude Code (`cc`), one Claude Code agent given a brief, the training partitions and the scorer, and no prescribed workflow. Smoke runs named `ar-` used an earlier version of it, autoresearch, which prescribed Karpathy's keep-or-revert loop.
_Avoid_: approach, framework, arm, autoresearch (for `cc`)

**Brief**:
What a Claude Code run's agent is told, as its CLAUDE.md: the goal, what it has, the shared task text and the rules. It never says how to work. A brief variant appends one section and is recorded in the run's manifest: the orchestrator variant asks the agent to hand the work to subagents and spend its own turns on choosing and briefing. The subagents variant only says the agent may use subagents if it needs them.
_Avoid_: program, PROGRAM.md, prompt, instructions

**Watchdog**:
The hook that sends a Claude Code agent back to work with a neutral message when it ends its turn before the run has spent its budget, since a headless session would otherwise end there. The message says the run goes on and not to stop to summarize or report, never how to work.
_Avoid_: NEVER STOP, nudge, keep-alive

**Cost**:
What a run's model calls would cost at API list prices, priced per token type: uncached input, cache writes, cache reads and output. It is the axis of RQ2.
_Avoid_: spend, budget on its own

**Best-so-far program**:
The candidate with the highest fitness that a run has found up to a given cost.
_Avoid_: current best, champion

**Cost budget (B)**:
The cost at which RQ2's hypothesis compares the runs' best-so-far programs. It is the smallest cost any run on an arm reached, so the largest cost every run covers. The $5 that ends every run of both methods is their stopping rule, not a cost budget.
_Avoid_: readout cost, b\*, matched budget, budget on its own

**Run**:
One search by one method on one arm, kept in its own dir under `runs/` and named `<method>-<arm>-<nn>`.
_Avoid_: experiment, trial, job
