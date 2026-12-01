# Bloom and beyond

Per-partition summaries that let a query engine skip partitions for `LIKE '%pattern%'` queries. Two LLM-driven methods search for summaries that prune more than a tuned n-gram Bloom filter at the same metadata budget: ShinkaEvolve (population-based evolution) and Claude Code (one coding agent, given a brief and no prescribed workflow, that can study the training data), compared on cost.

Read `CONTEXT.md` before naming anything.

## Layout

- `pipeline/`: raw data to partitions, one folder per dataset (`wikipedia/`, `theStack/` for code and Python), then `generate_queries.py` for the workloads of both. Writes to `data/` (ignored). `pipeline/CONTEXT.md` lists the steps and what each writes.
- `scoring/`: the shared problem. The evaluator scores a candidate on training partitions and queries.
- `baselines/`: the Bloom filter with and without a stop-list, and the scripts that tune them. The tuned filter is also the seed both methods start from.
- `methods/shinka/`, `methods/claude_code/`: the two compared methods.
- `cloud/`: the Modal image, data volumes, scoring function and the Claude Code sandbox.
- `analysis/`: the thesis figures, drawn from the held-out scores and run manifests (`uv run python -m analysis.figures`, PDFs into `analysis/figures/`).
- `runs/`: one dir per run, named `<method>-<arm>-<nn>` (`sh`/`cc`, `mh`/`wp`/…; smoke runs `ar-` are the earlier autoresearch version). Numbers are never reused.

## Invariants

- **Sound**: a summary never prunes a partition that contains the query. A candidate that does scores 0.
- **Held-out**: searches and tuning use only training partitions and queries. Results are reported only on held-out partitions and test queries.
- **Frozen**: workloads are fixed by their manifest checksums and are regenerated only after an explicit decision.
- **Reproducible**: every random choice is seeded and the seed recorded. Every derived dataset has a manifest. Sizes are counted in UTF-8 bytes.

## Conventions

- Run Python through `uv run`.
- Pipeline scripts have a docstring with their rules and usage, write to `.tmp` then rename, skip finished outputs, and check their output against an independent count.
- Cost is computed per token type (uncached input, cache writes, cache reads, output) at API list prices by `methods/cost.py`, from the LLM proxy's `llm_calls/` and the Claude Code transcripts. A run's budget is in dollars, the same for both methods. ShinkaEvolve's own database lumps cached and uncached input together, so it is never used for cost.

## Gotchas

- **DuckDB**: stream large results through a `TEMP TABLE` or `COPY … TO`, since streaming into Python runs on one core. `offset` is reserved. `strlen()` counts bytes, `length()` characters.
- **Military history** is the exact `weighted_tags` entry `ext.pageassessments.project/Military history|<weight>`, not a category; task forces are separate tags.
- **Wikipedia dump**: `data/wikipedia/raw/` is an archived snapshot that can't be downloaded again, so it is read-only. 13 articles have no `page_type`; 7 redirects look like articles (their text starts `REDIRECT `); plain-text sizes come from the split, not the dump's `text_bytes`.
- **The Stack v3**: one row is a repository with a nested `files[]` list; `content` is 97% of a shard. To read metadata only, use pyarrow with leaf columns (`files.list.element.language`) over HTTP ranges; DuckDB's `unnest(files)` downloads the content too. Each repository sits in one shard, stored A→Z by name.
- **Modal**: the CPU's name is hidden and machines differ, so CPU time isn't comparable between scores; pruning results are. Going over memory kills the whole container, not one child process.
- **ShinkaEvolve**: a proposal that keeps failing uses up a generation, so a run can end with fewer programs than generations; check `programs` in its manifest. Stop a run with SIGTERM or Ctrl-C. Each model's `route` in `methods/shinka/config.yaml` sends its calls through the API (`api`, `ANTHROPIC_API_KEY`) or `claude -p` (`cli`, the Claude login; `cache: none` turns the CLI's caching off); the manifest records the routes. Smoke runs sh-mh-00 to 02 went through `claude -p` with the CLI's caching on and aren't cost-comparable with later runs.
- **Memory**: process the Wikipedia text one partition file at a time, and The Stack's text one shard at a time (a sort over all of it runs out of memory). Multiprocessing workers must be defined at module level (spawn).
