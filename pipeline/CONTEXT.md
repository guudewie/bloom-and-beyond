# pipeline/

Turns each dataset's raw data into partitions (and later workloads). One folder per dataset. Every script writes to `data/<dataset>/` (gitignored), which can be rebuilt by rerunning the steps in order. Downloads are pinned by revision and checked by SHA-256. Each script's docstring has its rules and usage.

## theStack/

The Stack v3: code and its Python subset. Run from the repo root with `uv run pipeline/theStack/<script>.py`.

| Step | Script | Writes to `data/theStack/` |
|---|---|---|
| 1 | `sample_shards.py`: draw 45 of 8,192 shards (seed recorded) | `shards.json` |
| 2 | `read_metadata.py`: file metadata without text, for the sample and 3 probe shards | `metadata/` |
| 3 | `check_sample.py`: one-time check that the sample is fair, and its sizes | `reference/`, `sample_check.txt` |
| 4 | `download_shards.py`: the sampled shards in full (about 17 GB) | `raw/` |
| 5 | `extract_files.py`: keep programming-language, non-vendored files up to 250 KB; split per repository | `files/` |
| 6 | `build_partitions.py`: 250 KB partitions in the dataset's own order | `sorted/` (intermediate), `partitions_250kb/` |

`linguist.py` is shared by steps 3 and 5: the pinned Linguist list that defines which languages count as code.

`partitions_250kb/` is what the experiments read: the partition sets, dev samples, evolution sample, `boundaries/` and `manifest.json`.

## wikipedia/

English Wikipedia articles and their Military history subset, from the CirrusSearch dump of 2026-09-06. Run from the repo root with `uv run pipeline/wikipedia/<script>.py`.

| Step | Script | Writes to `data/wikipedia/` |
|---|---|---|
| 1 | `download_cirrus.sh`: the dump's 66 files (about 40 GB), with the listing and `SHA256SUMS` | `raw/` |
| 2 | `convert_cirrus.py`: keep real articles with text, one Parquet file per dump file | `parquet/` |
| 3 | `make_split.py`: training or held-out per article, and the Military history flag | `splits/` |
| 4 | `build_partitions.py`: 250 KB partitions sorted by `page_id` | `partitions_250kb/` |

Step 1 can't be repeated, since the dump is an archived snapshot. `raw/` is read-only and everything after it can be rebuilt from it.

`partitions_250kb/` is what the experiments read: the partition sets, dev samples, evolution sample, `boundaries/` and `manifest.json`.
