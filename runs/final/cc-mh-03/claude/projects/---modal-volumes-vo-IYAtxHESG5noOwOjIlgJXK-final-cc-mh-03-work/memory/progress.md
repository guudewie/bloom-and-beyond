---
name: progress
description: State of the partition-summary search (scores, what worked, where scripts live)
metadata:
  type: project
---
- 2026-11-09: baseline 0.476. Dict of frequent grams (4g df>=.5, 6g>=.7, 10g>=.8) with exact EF-coded per-partition bits + 4-gram k=1 bloom for the rest scored 0.594 (submitted, commit ec7ffc7).
- Local tools in work/scratch: ev.py (local eval on 693 partitions, queries.pkl), anal.pkl + sim2.py (fast simulator of dict/bloom configs), search.py (greedy).
- Local eval underestimates scorer's absent cells for long queries (scorer's absent queries easier for 16-byte).
- v4 (commit c93eabd) scored 0.631: ribbon (w=128, 1.04x) 1-bit retrieval filter units instead of bloom; grams with df>=0.999 kept in dict (near-universal queries' few skippable partitions are tiny ones — per-query averaging makes them count). Small partitions fill spare space with extra units.
- np.unique is slow (hash-based in numpy 2); use sort-based uniq. Build limit ~0.6 s/partition.
- v5 0.646: +15-gram df .3-.6 ribbon unit (big common-16 gain). v6 0.6546: rANS (8-entry symbols, per-level p in shared) for dict bits, EF fallback per segment by cost.
- Sim (scratch/sim4.py evaluate4, hyp.py) says allocation is near plateau; marginal ~0.003-0.004 score per 1000 bits.
