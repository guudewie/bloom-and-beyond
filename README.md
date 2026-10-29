# Bloom and beyond

Can LLM-driven search find partition summaries that beat a tuned n-gram Bloom filter for substring search?

A query engine stores a small summary per partition and skips any partition whose summary shows that a `LIKE '%pattern%'` query cannot match. This repository compares two ways of searching for better summaries, both on Claude Opus 5.5:

- **ShinkaEvolve**: population-based program evolution.
- **Autoresearch**: one coding agent in a keep-or-revert loop that can study the training data.

## Research questions

1. Does LLM-driven search beat the Bloom filter with a tuned stop-list at the same metadata budget (6,250 bytes per partition)?
2. How does autoresearch compare with ShinkaEvolve as a function of search cost?
3. Does searching on a narrow subset (Military history, Python) beat searching on the full dataset (Wikipedia, code)?

## Reproducing

To be added.
