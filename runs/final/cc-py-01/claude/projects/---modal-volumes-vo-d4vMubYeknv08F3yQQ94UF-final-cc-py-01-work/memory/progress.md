---
name: progress
description: State of the partition-summary research run (best score, what worked, local tools)
metadata:
  type: project
---
Best real score 0.8792 (2026-11-10, commit 77804eb): hierarchical exact vocab of frequent 4/6/10/16-grams (df>=0.4, coded conditionally on parent sub-grams, Rice/raw bins) + 2-plane ribbon filter (GF(2), w=64, 1.06 bits/item) for remaining 4-grams.
Local proxy: scratch/harness.py (my own queries over 349 partitions, ~0.04 below real), scratch/full1.pkl cached train stats, scratch/mksh.py makes shared for thresholds.
**Why:** run can be stopped any time; only submissions count.
**How to apply:** submit every improvement immediately; answer CPU on scorer ~2.6x local estimate (73s of 150).
