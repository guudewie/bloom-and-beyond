---
name: partition-summary-progress
description: "State of the partition-summary research run (scores, what worked, scratch tooling)"
metadata:
  node_type: memory
  type: project
  originSessionId: cbacd683-34c0-4949-be77-7ad376069099
  modified: 2026-11-09T22:57:33.074Z
---

Baseline 0.479. 16g dict+4g bloom 0.5193; p5 (mixed bloom: rare 3g, 4g<0.7 rare k=2, 6g df .35-.5, + 16g dict) 0.5339; p6 XOR filter (1-bit fp, global hashing, per-partition subsample rate header) 0.5466; p7 ribbon filter w=64 load .95 0.5739; p9 tiered fill (5g df .2-.9 tier2) + fp32 shared 0.5801 committed. Model scripts: tier.py (priority tiers), xorm.py (xscore ovh param).
Findings: retuning bloom n/thresholds, multi-length blooms, rarity-winnowing, exact conditional 2/3-gram coding all lose (bloom is capacity-bound, exact coding too costly). Common cells need exact dict bitmaps of query-length phrases.
Tooling in scratch/: all.bin+offs.npy (partitions), queries.pkl (local 12-cell queries), ev.py <prog> (local scorer, ~0.03 below real), simB/opt2/opt3 (analytic bloom-allocation model).
**Why:** run may stop anytime; resume from here. **How to apply:** submit every improvement immediately.
