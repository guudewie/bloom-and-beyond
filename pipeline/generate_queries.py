"""Generate the query workloads and probes of both datasets, with their correct answers.

Each arm gets three files, all labelled on one partition set:
  <arm>_train   1,200 queries on the partitions the arm searches on
  <arm>_test    1,200 queries on the arm's held-out partitions
  <arm>_probe   extra queries that only catch unsound summaries and never count for fitness

Rules for a workload query
- A query is an exact, case-sensitive substring of one article or file (a "source"), counted in
  UTF-8 bytes. Lengths: 6, 10 and 16 bytes. It never splits a character.
- It stays on one line: no newline, carriage return or NUL. Sources are joined by a newline inside
  a partition, so a query can't cross from one source to the next.
- It holds no two spaces or tabs in a row, so that indentation doesn't fill the common group.
- Every other byte is allowed, including '_', '%' and backslash. An engine escapes them in LIKE.
- Sampling rule B: pick a source of the partition set uniformly at random, then a position inside
  it uniformly among its valid ones (rejection sampling, at most 100 tries per source).
- Selectivity p = number of partitions of the set that contain the query; P = number of partitions.
  Groups: rare 1 <= p <= 1% of P, medium <= 20% of P, common > 20% of P, absent p = 0.
- Absent queries: a sampled pattern with one interior ASCII byte replaced by an ASCII byte from a
  random position of a random sampled source, kept only if p = 0 and the rules above still hold.
- 100 queries per length x group. Fewer than 100 candidates in any cell is an error.
- Training workloads are generated first; test queries never repeat a training query of the dataset.

Rules for a probe query
- Lengths 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16 and 32 bytes, so that a candidate that assumes a
  length the workloads don't use gets caught.
- Only two of the rules above apply: no NUL, and no split character. Newlines and whitespace runs
  are allowed, because a sound summary has to be sound for every query.
- Per length, up to 150 plain queries, 50 with multi-byte characters and 20 mutated ones.
- Everything happens inside 6 evenly spaced blocks of 50 partitions: the only partitions a probe
  checks. So every plain and multi-byte probe query occurs in a partition it is checked against.
  The manifest lists these partitions.

Every random choice comes from random.Random("<seed>|<file name>|<length>"), so a change to one
workload never moves another.

Checks: every sampled pattern occurs in a partition (pass 1), the partitions found in pass 2 match
the counts of pass 1, every partition was read, every cell is full, no test query repeats a
training query, the written patterns obey the rules, and a separate search with bytes.find on 6
blocks of partitions (for a workload) or all probe partitions gives the same answers.

Output (data/<dataset>/queries_250kb/, with --dev data/<dataset>/queries_dev/):
  <file name>.parquet   query_id, length_bytes, selectivity_group (probe: kind), pattern, source_id,
                        partition_ids (sorted ids of the partitions that contain the query)
  manifest.json         rules, seed, partition set and SHA-256 per file
Finished files are skipped, so the script can be rerun after an interruption.

Usage (from the repo root, after each dataset's build_partitions.py):
  uv run pipeline/generate_queries.py [--dev]
--dev labels everything on the dev samples, with training and test on the same partitions. It is
for building and debugging only.
"""
import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SEED = 20261030
WORKERS = 8
CHUNK_PARTITIONS = 500

LENGTHS = (6, 10, 16)
PER_CELL = 100
CANDIDATES_PER_LENGTH = 30_000
MUTATIONS_PER_LENGTH = 3_000
RARE_MAX_SHARE = 0.01
MEDIUM_MAX_SHARE = 0.20
TRIES_PER_SOURCE = 100

PROBE_LENGTHS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 32)
PROBE_PLAIN = 150
PROBE_MULTIBYTE = 50
PROBE_MUTATED = 20
PROBE_DRAWS = 4_000
BLOCKS = 6
BLOCK_PARTITIONS = 50

QUERY_BANNED = re.compile(rb"[\0\n\r]|[ \t]{2}")
PROBE_BANNED = re.compile(rb"\0")
SEPARATOR = b"\n"  # joins the sources of a partition

# Dataset folder -> the column that identifies a source, and its arms:
# arm -> (partition set searched on, held-out partition set, dev sample).
DATASETS = {
    "wikipedia": {
        "source_id": "page_id",
        "arms": {
            "wikipedia": ("evolution_wikipedia", "wikipedia_heldout", "dev_wikipedia"),
            "military_history": ("military_history_train", "military_history_heldout", "dev_military_history"),
        },
    },
    "theStack": {
        "source_id": "file_number",
        "arms": {
            "code": ("evolution_code", "code_heldout", "dev_code"),
            "python": ("python_train", "python_heldout", "dev_python"),
        },
    },
}


# --- matching, in worker processes ---------------------------------------------------------------

_PATTERNS = {}


def init_worker(patterns):
    global _PATTERNS
    _PATTERNS = patterns


def read_partitions(task):
    """(partition id, the partition's sources joined into one bytes object) for an id range."""
    folder, first_id, last_id = task
    table = pq.read_table(folder, columns=["partition_id", "text"],
                          filters=[("partition_id", ">=", first_id), ("partition_id", "<=", last_id)])
    joined = {}
    for partition_id, text in zip(table.column("partition_id").to_pylist(), table.column("text").to_pylist()):
        joined.setdefault(partition_id, []).append(text.encode("utf-8"))
    return [(partition_id, SEPARATOR.join(sources)) for partition_id, sources in joined.items()]


def patterns_in(data):
    """The patterns that occur in data, looking up every window of every length."""
    found = set()
    for length, patterns in _PATTERNS.items():
        for start in range(len(data) - length + 1):
            window = data[start:start + length]
            if window in patterns:
                found.add(window)
    return found


def count_chunk(task):
    """In how many partitions of the id range each pattern occurs."""
    counts = Counter()
    for _, data in read_partitions(task):
        counts.update(patterns_in(data))
    return counts


def match_chunk(task):
    """(partition id, the patterns that occur in it) per partition of the id range."""
    return [(partition_id, patterns_in(data)) for partition_id, data in read_partitions(task)]


def search_chunk(task):
    """Like match_chunk, but searching for one pattern at a time: the independent check."""
    results = []
    for partition_id, data in read_partitions(task):
        found = {pattern for patterns in _PATTERNS.values() for pattern in patterns if pattern in data}
        results.append((partition_id, found))
    return results


def run_chunks(worker, tasks, patterns):
    """Run worker over the id ranges. Patterns are grouped by length, each group a set."""
    by_length = {}
    for pattern in patterns:
        by_length.setdefault(len(pattern), set()).add(pattern)
    with ProcessPoolExecutor(WORKERS, initializer=init_worker, initargs=(by_length,)) as pool:
        return list(pool.map(worker, tasks))


# --- partition sets ------------------------------------------------------------------------------

def partition_ids(partitions_dir, partition_set):
    table = pq.read_table(partitions_dir / "boundaries" / f"{partition_set}.parquet", columns=["partition_id"])
    return sorted(table.column("partition_id").to_pylist())


def all_chunks(partitions_dir, partition_set, ids):
    """Id ranges that cover the set, CHUNK_PARTITIONS at a time, so no worker holds more than one."""
    folder = str(partitions_dir / partition_set)
    return [(folder, ids[i], ids[min(i + CHUNK_PARTITIONS, len(ids)) - 1])
            for i in range(0, len(ids), CHUNK_PARTITIONS)]


def spaced_blocks(partitions_dir, partition_set, ids):
    """Id ranges of BLOCKS evenly spaced blocks of BLOCK_PARTITIONS partitions."""
    folder = str(partitions_dir / partition_set)
    last_start = len(ids) - BLOCK_PARTITIONS
    starts = [i * last_start // (BLOCKS - 1) for i in range(BLOCKS)]
    return [(folder, ids[start], ids[start + BLOCK_PARTITIONS - 1]) for start in starts]


def read_source_ids(partitions_dir, partition_set, source_id):
    table = pq.read_table(partitions_dir / partition_set, columns=[source_id])
    return sorted(table.column(source_id).to_pylist())


def read_sources(partitions_dir, partition_set, source_id, wanted):
    """UTF-8 text of the wanted sources, reading the set's files in batches."""
    wanted_array = pa.array(sorted(wanted), type=pa.int64())
    sources = {}
    for path in sorted((partitions_dir / partition_set).glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1_024, columns=[source_id, "text"]):
            ids = batch.column(source_id).cast(pa.int64())
            rows = batch.filter(pc.is_in(ids, value_set=wanted_array))
            for identifier, text in zip(rows.column(source_id).to_pylist(), rows.column("text").to_pylist()):
                sources[identifier] = text.encode("utf-8")
    return sources


def read_block_sources(blocks, source_id):
    """UTF-8 text of every source in the blocks."""
    sources = {}
    for folder, first_id, last_id in blocks:
        table = pq.read_table(folder, columns=[source_id, "text"],
                              filters=[("partition_id", ">=", first_id), ("partition_id", "<=", last_id)])
        for identifier, text in zip(table.column(source_id).to_pylist(), table.column("text").to_pylist()):
            sources[identifier] = text.encode("utf-8")
    return sources


# --- sampling ------------------------------------------------------------------------------------

def is_continuation(byte):
    return byte & 0xC0 == 0x80


def cut_pattern(text, length, rng, banned):
    """A valid window of the text at a uniformly random position, or None if the tries find none."""
    positions = len(text) - length + 1
    if positions <= 0:
        return None
    for start in rng.sample(range(positions), min(positions, TRIES_PER_SOURCE)):
        end = start + length
        if is_continuation(text[start]) or (end < len(text) and is_continuation(text[end])):
            continue
        window = text[start:end]
        if not banned.search(window):
            return window
    return None


def random_ascii_byte(sources, source_ids, rng):
    while True:
        text = sources[rng.choice(source_ids)]
        if text:
            byte = text[rng.randrange(len(text))]
            if byte < 0x80:
                return byte


def mutate(pattern, sources, source_ids, rng, banned):
    """The pattern with one ASCII byte replaced (an interior one if it has any), or None."""
    interior = range(1, len(pattern) - 1) if len(pattern) > 2 else range(len(pattern))
    positions = [i for i in interior if pattern[i] < 0x80]
    if not positions:
        return None
    position = rng.choice(positions)
    byte = random_ascii_byte(sources, source_ids, rng)
    if byte == pattern[position]:
        return None
    mutated = pattern[:position] + bytes([byte]) + pattern[position + 1:]
    return None if banned.search(mutated) else mutated


def draw_candidates(draws, sources, source_ids, length, rng, exclude):
    """Two dicts, pattern -> source id: the sampled patterns and their mutations."""
    present = {}
    for identifier in draws:
        pattern = cut_pattern(sources[identifier], length, rng, QUERY_BANNED)
        if pattern is not None and pattern not in exclude:
            present.setdefault(pattern, identifier)

    mutated = {}
    bases = list(present)
    for base in rng.sample(bases, min(len(bases), MUTATIONS_PER_LENGTH)):
        pattern = mutate(base, sources, source_ids, rng, QUERY_BANNED)
        if pattern is not None and pattern not in present and pattern not in exclude:
            mutated.setdefault(pattern, present[base])
    return present, mutated


def selectivity_group(count, total_partitions):
    if count <= RARE_MAX_SHARE * total_partitions:
        return "rare"
    if count <= MEDIUM_MAX_SHARE * total_partitions:
        return "medium"
    return "common"


def select_queries(name, length, present, mutated, counts, total_partitions, rng):
    """PER_CELL patterns per group for one length, as (pattern, source id, group)."""
    missing = [pattern for pattern in present if counts[pattern] == 0]
    if missing:
        raise RuntimeError(f"{name}: {len(missing)} sampled {length}-byte patterns occur in no partition, "
                           f"e.g. {missing[0]!r}")
    cells = {"rare": [], "medium": [], "common": [], "absent": []}
    for pattern in present:
        cells[selectivity_group(counts[pattern], total_partitions)].append(pattern)
    cells["absent"] = [pattern for pattern in mutated if counts[pattern] == 0]

    print(f"  {length} bytes, candidates: " + ", ".join(f"{group} {len(cell):,}" for group, cell in cells.items()),
          flush=True)
    chosen = []
    for group, cell in cells.items():
        if len(cell) < PER_CELL:
            raise RuntimeError(f"{name}: only {len(cell)} candidates for {length} bytes, {group}")
        for pattern in rng.sample(cell, PER_CELL):
            source = present[pattern] if group != "absent" else mutated[pattern]
            chosen.append((pattern, source, group))
    return chosen


# --- one file ------------------------------------------------------------------------------------

def rng_for(name, length):
    return random.Random(f"{SEED}|{name}|{length}")


def answers_for(patterns, tasks):
    """pattern -> sorted ids of the partitions that contain it, and the number of partitions read."""
    answers = {pattern: [] for pattern in patterns}
    partitions_read = 0
    for chunk in run_chunks(match_chunk, tasks, patterns):
        for partition_id, found in chunk:
            partitions_read += 1
            for pattern in found:
                answers[pattern].append(partition_id)
    return {pattern: sorted(ids) for pattern, ids in answers.items()}, partitions_read


def write_parquet(rows, group_column, path):
    schema = pa.schema([("query_id", pa.string()), ("length_bytes", pa.int32()), (group_column, pa.string()),
                        ("pattern", pa.string()), ("source_id", pa.int64()), ("partition_ids", pa.list_(pa.int32()))])
    tmp_path = path.with_name(path.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp_path)
    os.replace(tmp_path, path)


def build_workload(name, partitions_dir, partition_set, source_id, exclude, path):
    started = time.time()
    ids = partition_ids(partitions_dir, partition_set)
    chunks = all_chunks(partitions_dir, partition_set, ids)

    all_source_ids = read_source_ids(partitions_dir, partition_set, source_id)
    rngs = {length: rng_for(name, length) for length in LENGTHS}
    draws = {length: rngs[length].choices(all_source_ids, k=CANDIDATES_PER_LENGTH) for length in LENGTHS}
    wanted = {identifier for length in LENGTHS for identifier in draws[length]}
    sources = read_sources(partitions_dir, partition_set, source_id, wanted)
    source_ids = sorted(sources)
    print(f"  read {len(sources):,} sources ({time.time() - started:.0f} s)", flush=True)

    candidates = {}
    for length in LENGTHS:
        candidates[length] = draw_candidates(draws[length], sources, source_ids, length, rngs[length], exclude)
    del sources

    # Pass 1: selectivity of every candidate.
    patterns = {pattern for present, mutated in candidates.values() for pattern in (*present, *mutated)}
    counts = Counter()
    for chunk_counts in run_chunks(count_chunk, chunks, patterns):
        counts.update(chunk_counts)
    print(f"  pass 1: {len(patterns):,} candidates on {len(ids):,} partitions ({time.time() - started:.0f} s)", flush=True)

    chosen = {}
    for length in LENGTHS:
        present, mutated = candidates[length]
        chosen[length] = select_queries(name, length, present, mutated, counts, len(ids), rngs[length])

    # Pass 2: the partitions of the chosen queries.
    chosen_patterns = [pattern for length in LENGTHS for pattern, _, _ in chosen[length]]
    answers, partitions_read = answers_for(chosen_patterns, chunks)
    if partitions_read != len(ids):
        raise RuntimeError(f"{name}: read {partitions_read} partitions, the boundaries list {len(ids)}")
    for pattern in chosen_patterns:
        if len(answers[pattern]) != counts[pattern]:
            raise RuntimeError(f"{name}: pass 2 disagrees with pass 1 for {pattern!r}")
    print(f"  pass 2: {len(chosen_patterns):,} queries ({time.time() - started:.0f} s)", flush=True)

    rows = []
    for length in LENGTHS:
        numbers = Counter()
        for pattern, source, group in chosen[length]:
            rows.append({"query_id": f"{name}/{length}/{group}/{numbers[group]:03d}", "length_bytes": length,
                         "selectivity_group": group, "pattern": pattern.decode("utf-8"), "source_id": source,
                         "partition_ids": answers[pattern]})
            numbers[group] += 1
    write_parquet(rows, "selectivity_group", path)


def build_probe(name, partitions_dir, partition_set, source_id, path):
    started = time.time()
    ids = partition_ids(partitions_dir, partition_set)
    blocks = spaced_blocks(partitions_dir, partition_set, ids)
    sources = read_block_sources(blocks, source_id)
    source_ids = sorted(sources)

    chosen = []
    for length in PROBE_LENGTHS:
        rng = rng_for(name, length)
        plain, multibyte, mutated = {}, {}, {}
        for identifier in rng.choices(source_ids, k=PROBE_DRAWS):
            if len(plain) >= PROBE_PLAIN and len(multibyte) >= PROBE_MULTIBYTE:
                break
            pattern = cut_pattern(sources[identifier], length, rng, PROBE_BANNED)
            if pattern is None:
                continue
            target, limit = (multibyte, PROBE_MULTIBYTE) if any(b >= 0x80 for b in pattern) else (plain, PROBE_PLAIN)
            if len(target) < limit:
                target.setdefault(pattern, identifier)
        for base in plain:
            if len(mutated) >= PROBE_MUTATED:
                break
            pattern = mutate(base, sources, source_ids, rng, PROBE_BANNED)
            if pattern is not None and pattern not in plain and pattern not in multibyte:
                mutated.setdefault(pattern, plain[base])
        for kind, patterns in (("plain", plain), ("multibyte", multibyte), ("mutated", mutated)):
            chosen += [(pattern, source, kind) for pattern, source in patterns.items()]

    answers, _ = answers_for([pattern for pattern, _, _ in chosen], blocks)
    rows, numbers = [], Counter()
    for pattern, source, kind in chosen:
        if kind != "mutated" and not answers[pattern]:
            raise RuntimeError(f"{name}: sampled pattern {pattern!r} occurs in no probe partition")
        key = (len(pattern), kind)
        rows.append({"query_id": f"{name}/{len(pattern)}/{kind}/{numbers[key]:03d}", "length_bytes": len(pattern),
                     "kind": kind, "pattern": pattern.decode("utf-8"), "source_id": source,
                     "partition_ids": answers[pattern]})
        numbers[key] += 1
    write_parquet(rows, "kind", path)
    print(f"  {len(rows):,} probe queries on {BLOCKS * BLOCK_PARTITIONS} partitions ({time.time() - started:.0f} s)",
          flush=True)


# --- checks --------------------------------------------------------------------------------------

def check_answers_by_search(name, rows, tasks):
    """The stored answers on these partitions must equal a search with bytes.find."""
    patterns = [row["pattern"].encode("utf-8") for row in rows]
    stored = {}
    for pattern, row in zip(patterns, rows):
        for partition_id in row["partition_ids"]:
            stored.setdefault(partition_id, set()).add(pattern)
    for chunk in run_chunks(search_chunk, tasks, patterns):
        for partition_id, found in chunk:
            if found != stored.get(partition_id, set()):
                raise RuntimeError(f"{name}: search disagrees with the stored answers on partition {partition_id}")


def check_workload(name, path, partitions_dir, partition_set, exclude):
    rows = pq.read_table(path).to_pylist()
    patterns = [row["pattern"].encode("utf-8") for row in rows]
    if len(set(patterns)) != len(patterns):
        raise RuntimeError(f"{name}: repeated query")
    if exclude.intersection(patterns):
        raise RuntimeError(f"{name}: repeats a training query")
    cells = Counter((row["length_bytes"], row["selectivity_group"]) for row in rows)
    if len(cells) != 12 or set(cells.values()) != {PER_CELL}:
        raise RuntimeError(f"{name}: cells are not full: {cells}")
    total = len(partition_ids(partitions_dir, partition_set))
    for row, pattern in zip(rows, patterns):
        count = len(row["partition_ids"])
        expected = "absent" if count == 0 else selectivity_group(count, total)
        if len(pattern) != row["length_bytes"] or QUERY_BANNED.search(pattern) or expected != row["selectivity_group"]:
            raise RuntimeError(f"{name}: {row['query_id']} breaks a rule")
    ids = partition_ids(partitions_dir, partition_set)
    check_answers_by_search(name, rows, spaced_blocks(partitions_dir, partition_set, ids))


def check_probe(name, path, partitions_dir, partition_set):
    rows = pq.read_table(path).to_pylist()
    ids = partition_ids(partitions_dir, partition_set)
    check_answers_by_search(name, rows, spaced_blocks(partitions_dir, partition_set, ids))


# --- main ----------------------------------------------------------------------------------------

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_patterns(path):
    return {pattern.encode("utf-8") for pattern in pq.read_table(path, columns=["pattern"]).column("pattern").to_pylist()}


def write_manifest(out_dir, partitions_dir, partition_sets):
    probe_partitions = {}
    for name, partition_set in partition_sets.items():
        if name.endswith("_probe"):
            ids = partition_ids(partitions_dir, partition_set)
            ranges = spaced_blocks(partitions_dir, partition_set, ids)
            probe_partitions[name] = [i for _, first, last in ranges for i in ids if first <= i <= last]
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "rules": __doc__,
        "generator_sha256": sha256(__file__),
        "partition_manifest_sha256": sha256(partitions_dir / "manifest.json"),
        "partition_sets": partition_sets,
        "probe_partitions": probe_partitions,
        "files": {path.name: sha256(path) for path in sorted(out_dir.glob("*.parquet"))},
    }
    tmp_path = out_dir / "manifest.json.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp_path, out_dir / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev", action="store_true", help="check the script on the dev samples")
    args = parser.parse_args()

    for dataset, settings in DATASETS.items():
        partitions_dir = Path("data") / dataset / "partitions_250kb"
        out_dir = Path("data") / dataset / ("queries_dev" if args.dev else "queries_250kb")
        out_dir.mkdir(parents=True, exist_ok=True)
        source_id = settings["source_id"]

        train_sets, test_sets = {}, {}
        for arm, (search_set, heldout_set, dev_set) in settings["arms"].items():
            train_sets[f"{arm}_train"] = dev_set if args.dev else search_set
            test_sets[f"{arm}_test"] = dev_set if args.dev else heldout_set
        probe_sets = {name.replace("_train", "_probe"): partition_set for name, partition_set in train_sets.items()}

        for name, partition_set in train_sets.items():
            path = out_dir / f"{name}.parquet"
            if not path.exists():
                print(f"{dataset}: {name} on {partition_set}", flush=True)
                build_workload(name, partitions_dir, partition_set, source_id, set(), path)
                check_workload(name, path, partitions_dir, partition_set, set())

        training_patterns = set()
        for name in train_sets:
            training_patterns |= read_patterns(out_dir / f"{name}.parquet")

        for name, partition_set in test_sets.items():
            path = out_dir / f"{name}.parquet"
            if not path.exists():
                print(f"{dataset}: {name} on {partition_set}", flush=True)
                build_workload(name, partitions_dir, partition_set, source_id, training_patterns, path)
                check_workload(name, path, partitions_dir, partition_set, training_patterns)

        for name, partition_set in probe_sets.items():
            path = out_dir / f"{name}.parquet"
            if not path.exists():
                print(f"{dataset}: {name} on {partition_set}", flush=True)
                build_probe(name, partitions_dir, partition_set, source_id, path)
                check_probe(name, path, partitions_dir, partition_set)

        write_manifest(out_dir, partitions_dir, {**train_sets, **test_sets, **probe_sets})
    print("done", flush=True)


if __name__ == "__main__":
    main()
