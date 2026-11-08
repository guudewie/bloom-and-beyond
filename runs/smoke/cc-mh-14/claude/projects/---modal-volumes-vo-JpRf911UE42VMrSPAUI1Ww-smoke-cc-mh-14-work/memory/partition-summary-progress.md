---
name: partition-summary-progress
description: "State of the partition-summary research run: best approach, proxy eval tooling in scratch/, scores so far"
metadata:
  node_type: memory
  type: project
  originSessionId: 92c996a6-26c9-4675-817f-3c7c454f2f91
  modified: 2026-11-07T20:27:58.370Z
---

Best so far (2026-11-07): hierarchical exact-presence dictionary of frequent n-grams (levels 4/.4,5/.6,6/.7,8/.7;
a level-n gram is coded only if its (n-1)-parents are present, Rice-coded per conditional-probability class)
+ k=1 Bloom over the remaining 4-grams. Real score 0.619 (baseline 0.476). Source: scratch/v3.py.

Tooling: scratch/evalp.py (proxy scorer, 200 partitions x 2400 proxy queries, tracks real score within ~0.02),
scratch/sweep.py <module> "<cfg dict>"..., scratch/sound.py (random-substring soundness check),
scratch/queries.pkl from scratch/genq2.py using df tables scratch/df{6,10,16}_*.npy.

**Why:** avoid redoing setup after context loss.
**How to apply:** start from v3 + sweep tooling; budget (50K bits) is the binding constraint.
