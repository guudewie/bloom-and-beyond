# Bloom and beyond

Per-partition summaries that let a query engine skip partitions for `LIKE '%pattern%'` queries. Two LLM-driven methods search for summaries that prune more than a tuned n-gram Bloom filter at the same metadata budget: ShinkaEvolve (population-based evolution) and Claude Code (one coding agent, given a brief and no prescribed workflow, that can study the training data), compared on cost.

## Layout

- `pipeline/`: raw data to partitions, one folder per dataset (`wikipedia/`, `theStack/` for code and Python), then `generate_queries.py` for the workloads of both. Writes to `data/` (ignored). `pipeline/CONTEXT.md` lists the steps and what each writes.
- `scoring/`: the shared problem. The evaluator scores a candidate on training partitions and queries.
- `baselines/`: the Bloom filter with and without a stop-list, and the scripts that tune them. The tuned filter is also the seed both methods start from.
- `methods/shinka/`, `methods/claude_code/`: the two compared methods.
- `cloud/`: the Modal image, data volumes, scoring function and the Claude Code sandbox.
- `analysis/`: the thesis figures, drawn from the held-out scores and run manifests (`uv run python -m analysis.figures`, PDFs into `analysis/figures/`).
- `runs/`: one dir per run, named `<method>-<arm>-<nn>` (`sh`/`cc`, `mh`/`wp`/…; smoke runs `ar-` are the earlier autoresearch version). Numbers are never reused.
