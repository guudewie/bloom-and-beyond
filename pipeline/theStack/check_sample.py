"""Step 3: check that the shard sample represents The Stack v3, and measure its size.

Questions:
1. Are repositories ordered across shards? If each shard held one language or one
   range of names, a random set of shards would not be a random set of repositories.
2. Does the sample's language mix match the dataset's own statistics
   (stats/train/stats_by_language.json, byte share per language)?
3. How much code and Python does the sample hold after the filters, compared with the
   Wikipedia arms (Wikipedia 33.1 GB, Military history 2.16 GB)?

Method:
- Ordering within a shard: the Spearman correlation between a repository's row in the
  shard and its repo_id, number of files, bytes and Python share. Also the share of
  neighbouring repo_paths in ascending order (about 0.5 if unsorted, 1.0 if sorted),
  and the first and last repo_path.
- Ordering across shards: the Spearman correlation between shard number and Python
  share. The spread of the Python share between shards is also compared with the spread
  when the same repositories are dealt to shards at random (SHUFFLES shuffles, seeded).
  If shards were ordered, the real spread would be clearly larger. The shuffles use
  their own seed, SHUFFLE_SEED.
  Both checks use all read shards, the probes included.
- Language mix: byte share per language in the sampled shards against the stats file,
  with the total variation distance (half the sum of absolute differences; 0 = identical).
- Filters: programming languages only (GitHub Linguist type `programming`), no
  vendored files, and files of at most 250 KB (one partition). Sizes with `license_type = permissive` are shown for reference; that
  filter was dropped (Decision Log 8.1).

Inputs: data/theStack/shards.json and data/theStack/metadata/ from steps 1 and 2.
On the first run it downloads two reference files to data/theStack/reference/: the
stats file at the pinned dataset revision, and Linguist's languages.yml at a pinned commit.

Output: data/theStack/sample_check.txt, which is also printed.

Usage: uv run pipeline/theStack/check_sample.py
Takes about a minute.
"""

import json
from pathlib import Path

import duckdb
import numpy as np
import requests
from scipy.stats import spearmanr

import linguist

DATA_DIR = Path("data/theStack")
SHARDS_FILE = DATA_DIR / "shards.json"
METADATA_DIR = DATA_DIR / "metadata"
REFERENCE_DIR = DATA_DIR / "reference"
REPORT_FILE = DATA_DIR / "sample_check.txt"

WIKIPEDIA_BYTES = 33.1e9
MILITARY_HISTORY_BYTES = 2.16e9

SHUFFLES = 200
SHUFFLE_SEED = 20261029
TOP_LANGUAGES = 20
SPREAD_LANGUAGES = ["JSON", "XML", "HTML", "Markdown", "C++", "Python", "JavaScript"]

# The filters applied in order. Each entry is a name and a SQL condition on sample_files.
FILTERS = [
    ("all files", "TRUE"),
    ("+ programming languages only", "is_programming"),
    ("+ not vendored", "is_programming AND NOT is_vendor"),
    ("+ files up to 250 KB (used)", "is_programming AND NOT is_vendor AND size_bytes <= 250000"),
    (
        "+ permissive (dropped)",
        "is_programming AND NOT is_vendor AND size_bytes <= 250000 AND license_type = 'permissive'",
    ),
]
USED_FILTER = "is_programming AND NOT is_vendor AND size_bytes <= 250000"


class Report:
    """Collects the report lines and prints each one as it is added."""

    def __init__(self):
        self.lines = []

    def add(self, line=""):
        print(line, flush=True)
        self.lines.append(line)

    def save(self, path):
        tmp_path = path.with_name(path.name + ".tmp")
        with open(tmp_path, "w") as handle:
            handle.write("\n".join(self.lines) + "\n")
        tmp_path.replace(path)


def gigabytes(byte_count):
    return f"{byte_count / 1e9:,.2f} GB"


def download_once(url, path):
    """Download url to path unless path already exists."""
    if path.exists():
        return
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(response.content)
    tmp_path.replace(path)


def load_dataset_stats(manifest):
    """Return the dataset's own bytes per language, from its stats file at the pinned revision."""
    stats_url = (
        f"https://huggingface.co/datasets/{manifest['dataset']}/resolve/{manifest['revision']}"
        "/stats/train/stats_by_language.json"
    )
    stats_path = REFERENCE_DIR / "stats_by_language.json"
    download_once(stats_url, stats_path)

    with open(stats_path) as handle:
        stats = json.load(handle)
    dataset_bytes = {}
    for entry in stats:
        dataset_bytes[entry["language"]] = entry["total_size_bytes"]
    return dataset_bytes


def load_tables(db, sample_numbers, programming):
    """Load the metadata into DuckDB and add the tables the checks share."""
    db.execute(f"CREATE TABLE repos AS SELECT * FROM read_parquet('{METADATA_DIR}/shard-*.repos.parquet')")
    db.execute(f"CREATE TABLE files AS SELECT * FROM read_parquet('{METADATA_DIR}/shard-*.files.parquet')")

    db.execute("CREATE TABLE programming (language VARCHAR)")
    db.executemany("INSERT INTO programming VALUES (?)", [[name] for name in programming])
    db.execute("CREATE TABLE sample_shards (shard INTEGER)")
    db.executemany("INSERT INTO sample_shards VALUES (?)", [[number] for number in sample_numbers])

    # The files of the sampled shards only, with a flag for programming languages.
    db.execute("""
        CREATE TABLE sample_files AS
        SELECT files.*, language IN (SELECT language FROM programming) AS is_programming
        FROM files
        WHERE shard IN (SELECT shard FROM sample_shards)
    """)

    # One row per repository in every read shard, with its bytes in total, in Python and permissive.
    db.execute("""
        CREATE TABLE repo_bytes AS
        SELECT
            repos.shard,
            repos.row_in_shard,
            repos.repo_id,
            repos.repo_path,
            repos.num_files,
            coalesce(sum(files.size_bytes), 0) AS bytes,
            coalesce(sum(files.size_bytes) FILTER (WHERE files.language = 'Python'), 0) AS python_bytes,
            coalesce(sum(files.size_bytes) FILTER (WHERE files.license_type = 'permissive'), 0) AS permissive_bytes
        FROM repos
        LEFT JOIN files ON files.shard = repos.shard AND files.row_in_shard = repos.row_in_shard
        GROUP BY repos.shard, repos.row_in_shard, repos.repo_id, repos.repo_path, repos.num_files
    """)


def report_totals(db, report, manifest, dataset_bytes):
    sample_size = len(manifest["sample"])
    scale = manifest["shard_count"] / sample_size
    repo_count = db.execute("SELECT count(*) FROM repos WHERE shard IN (SELECT shard FROM sample_shards)").fetchone()[0]
    file_count, byte_count = db.execute("SELECT count(*), sum(size_bytes) FROM sample_files").fetchone()

    sample_numbers = [shard["number"] for shard in manifest["sample"]]
    report.add(f"# Shard sample of {manifest['dataset']}, revision {manifest['revision'][:10]}")
    report.add(f"{sample_size} of {manifest['shard_count']} shards, seed {manifest['seed']}: {sample_numbers}")
    report.add(f"repositories: {repo_count:,}, scaled up x{scale:.1f} = {repo_count * scale / 1e6:.1f}M (card: ~173M)")
    report.add(f"files: {file_count:,}")
    report.add(
        f"bytes: {gigabytes(byte_count)}, scaled up = {byte_count * scale / 1e12:.2f} TB "
        f"(stats file: {sum(dataset_bytes.values()) / 1e12:.2f} TB)"
    )


def report_language_mix(db, report, dataset_bytes, linguist_names):
    report.add()
    report.add("## Language mix, all files: byte share in the sample against the stats file")

    sample_bytes = {}
    for language, byte_count in db.execute("SELECT language, sum(size_bytes) FROM sample_files GROUP BY language").fetchall():
        sample_bytes[language] = byte_count
    sample_total = sum(sample_bytes.values())
    dataset_total = sum(dataset_bytes.values())

    sample_share = {}
    dataset_share = {}
    for language in set(sample_bytes) | set(dataset_bytes):
        sample_share[language] = sample_bytes.get(language, 0) / sample_total
        dataset_share[language] = dataset_bytes.get(language, 0) / dataset_total

    distance = 0.0
    for language in sample_share:
        distance = distance + abs(sample_share[language] - dataset_share[language])
    report.add(f"total variation distance: {distance / 2:.4f}")

    report.add(f"{'language':<22}{'stats %':>10}{'sample %':>10}{'ratio':>8}")
    by_dataset_share = sorted(dataset_share, key=lambda language: dataset_share[language], reverse=True)
    for language in by_dataset_share[:TOP_LANGUAGES]:
        ratio = sample_share[language] / dataset_share[language]
        report.add(f"{language:<22}{100 * dataset_share[language]:>10.2f}{100 * sample_share[language]:>10.2f}{ratio:>8.2f}")

    missing_from_stats = sorted(set(sample_bytes) - set(dataset_bytes))
    missing_from_linguist = sorted(set(sample_bytes) - linguist_names)
    missing_bytes = sum(sample_bytes[language] for language in missing_from_linguist)
    report.add(f"sample languages missing from the stats file: {missing_from_stats}")
    report.add(
        f"sample languages missing from Linguist: {missing_from_linguist} "
        f"({100 * missing_bytes / sample_total:.3f}% of bytes)"
    )

    report.add()
    report.add("Spread over the sampled shards (share of each shard's bytes):")
    report.add(f"{'language':<12}{'stats %':>9}{'min':>8}{'median':>8}{'max':>8}{'shards below stats':>20}")
    shard_count = db.execute("SELECT count(*) FROM sample_shards").fetchone()[0]
    for language in SPREAD_LANGUAGES:
        rows = db.execute(
            """
            SELECT shard, sum(size_bytes) FILTER (WHERE language = ?) / sum(size_bytes)
            FROM sample_files
            GROUP BY shard
            """,
            [language],
        ).fetchall()
        shares = np.array([share or 0.0 for shard, share in rows]) * 100
        stats_percent = 100 * dataset_share[language]
        below = int((shares < stats_percent).sum())
        report.add(
            f"{language:<12}{stats_percent:>9.2f}{shares.min():>8.2f}{np.median(shares):>8.2f}"
            f"{shares.max():>8.2f}{below:>14} of {shard_count}"
        )


def report_sizes(db, report, manifest):
    sample_size = len(manifest["sample"])
    scale = manifest["shard_count"] / sample_size

    report.add()
    report.add("## Sizes after the filters (sampled shards)")
    report.add(
        f"{'filter':<30}{'code':>11}{'Python':>10}{'code / Wikipedia':>18}"
        f"{'Python / Mil. hist.':>21}{'dataset estimate':>18}"
    )
    for name, condition in FILTERS:
        code_bytes, python_bytes = db.execute(
            f"""
            SELECT sum(size_bytes), coalesce(sum(size_bytes) FILTER (WHERE language = 'Python'), 0)
            FROM sample_files
            WHERE {condition}
            """
        ).fetchone()
        report.add(
            f"{name:<30}{gigabytes(code_bytes):>11}{gigabytes(python_bytes):>10}"
            f"{100 * code_bytes / WIKIPEDIA_BYTES:>17.0f}%{100 * python_bytes / MILITARY_HISTORY_BYTES:>20.0f}%"
            f"{code_bytes * scale / 1e12:>15.2f} TB"
        )

    all_share, python_share = db.execute("""
        SELECT
            sum(size_bytes) FILTER (WHERE license_type = 'permissive') / sum(size_bytes),
            sum(size_bytes) FILTER (WHERE license_type = 'permissive' AND language = 'Python')
                / sum(size_bytes) FILTER (WHERE language = 'Python')
        FROM sample_files
    """).fetchone()
    report.add(f"permissive: {100 * all_share:.2f}% of all bytes, {100 * python_share:.2f}% of Python bytes")

    code_bytes, python_bytes = db.execute(
        f"""
        SELECT sum(size_bytes), sum(size_bytes) FILTER (WHERE language = 'Python')
        FROM sample_files
        WHERE {USED_FILTER}
        """
    ).fetchone()
    code_per_shard = code_bytes / sample_size
    python_per_shard = python_bytes / sample_size
    report.add(
        f"per shard: {gigabytes(code_per_shard)} of code, {gigabytes(python_per_shard)} of Python. "
        f"Shards to match Wikipedia: {WIKIPEDIA_BYTES / code_per_shard:.0f}, "
        f"to match Military history: {MILITARY_HISTORY_BYTES / python_per_shard:.0f}"
    )


def report_ordering_within_shards(db, report):
    report.add()
    report.add("## Ordering within shards")
    report.add("Spearman correlation with the row in the shard (about 0 means no order).")
    report.add("'sorted' is the share of neighbouring repo_paths in ascending order (about 0.5 if unsorted).")
    report.add(
        f"{'shard':<7}{'repo_id':>9}{'files':>8}{'bytes':>8}{'Python':>8}{'sorted':>8}   first and last repo_path"
    )

    shard_numbers = [row[0] for row in db.execute("SELECT DISTINCT shard FROM repo_bytes ORDER BY shard").fetchall()]
    for number in shard_numbers:
        columns = db.execute(
            """
            SELECT row_in_shard, repo_id, num_files, bytes, python_bytes, repo_path
            FROM repo_bytes
            WHERE shard = ?
            ORDER BY row_in_shard
            """,
            [number],
        ).fetchnumpy()
        rows = columns["row_in_shard"]
        python_share = columns["python_bytes"] / np.maximum(columns["bytes"], 1)
        paths = list(columns["repo_path"])

        ascending_pairs = 0
        for index in range(len(paths) - 1):
            if paths[index] <= paths[index + 1]:
                ascending_pairs = ascending_pairs + 1
        sorted_share = ascending_pairs / (len(paths) - 1)

        report.add(
            f"{number:05d}"
            f"{spearmanr(rows, columns['repo_id']).statistic:>+11.3f}"
            f"{spearmanr(rows, columns['num_files']).statistic:>+8.3f}"
            f"{spearmanr(rows, columns['bytes']).statistic:>+8.3f}"
            f"{spearmanr(rows, python_share).statistic:>+8.3f}"
            f"{sorted_share:>8.3f}   {paths[0]} ... {paths[-1]}"
        )


def share_per_shard(shard_index, part_bytes, total_bytes, shard_count):
    """Return part_bytes / total_bytes summed per shard. shard_index runs from 0 to shard_count - 1."""
    part_sums = np.bincount(shard_index, weights=part_bytes, minlength=shard_count)
    total_sums = np.bincount(shard_index, weights=total_bytes, minlength=shard_count)
    return part_sums / total_sums


def report_ordering_across_shards(db, report, seed):
    report.add()
    report.add("## Ordering across shards")
    columns = db.execute("SELECT shard, bytes, python_bytes, permissive_bytes FROM repo_bytes").fetchnumpy()
    shard_numbers = np.unique(columns["shard"])
    shard_count = len(shard_numbers)
    # Position of each repository's shard in shard_numbers, so it can be used with bincount.
    shard_index = np.searchsorted(shard_numbers, columns["shard"])

    python_share = share_per_shard(shard_index, columns["python_bytes"], columns["bytes"], shard_count)
    permissive_share = share_per_shard(shard_index, columns["permissive_bytes"], columns["bytes"], shard_count)
    report.add(
        f"Spearman correlation with shard number over {shard_count} shards: "
        f"Python share {spearmanr(shard_numbers, python_share).statistic:+.3f}, "
        f"permissive share {spearmanr(shard_numbers, permissive_share).statistic:+.3f}"
    )

    # Deal the same repositories to shards at random, keeping each shard's size, and
    # record the spread of the shares each time.
    rng = np.random.default_rng(seed)
    shuffled_python_spread = []
    shuffled_permissive_spread = []
    for _ in range(SHUFFLES):
        shuffled_index = rng.permutation(shard_index)
        shuffled_python_spread.append(
            share_per_shard(shuffled_index, columns["python_bytes"], columns["bytes"], shard_count).std()
        )
        shuffled_permissive_spread.append(
            share_per_shard(shuffled_index, columns["permissive_bytes"], columns["bytes"], shard_count).std()
        )
    shuffled_python_spread = np.array(shuffled_python_spread)
    shuffled_permissive_spread = np.array(shuffled_permissive_spread)

    for name, observed, shuffled in [
        ("Python", python_share.std(), shuffled_python_spread),
        ("permissive", permissive_share.std(), shuffled_permissive_spread),
    ]:
        p_value = (shuffled >= observed).mean()
        report.add(
            f"spread (std) of the {name} share between shards: {100 * observed:.2f} points, "
            f"random shuffle {100 * shuffled.mean():.2f} points (p = {p_value:.2f}, {SHUFFLES} shuffles)"
        )
    percentages = " ".join(f"{100 * share:.1f}" for share in python_share)
    report.add(f"Python % per shard: {percentages}")


def report_repeated_paths(db, report):
    report.add()
    report.add("## Repeated file paths within a repository (sampled shards)")
    repeated_rows, all_rows, repeated_repos, all_repos = db.execute("""
        SELECT sum(path_count - distinct_paths), sum(path_count),
               count(*) FILTER (WHERE path_count > distinct_paths), count(*)
        FROM (
            SELECT shard, row_in_shard, count(*) AS path_count, count(DISTINCT file_path) AS distinct_paths
            FROM sample_files
            GROUP BY shard, row_in_shard
        )
    """).fetchone()
    report.add(
        f"{repeated_rows:,} of {all_rows:,} file rows repeat a path in their repository, "
        f"in {repeated_repos:,} of {all_repos:,} repositories"
    )


def main():
    with open(SHARDS_FILE) as handle:
        manifest = json.load(handle)
    sample_numbers = [shard["number"] for shard in manifest["sample"]]
    probe_numbers = [shard["number"] for shard in manifest["probes"]]
    expected_numbers = sorted(set(sample_numbers) | set(probe_numbers))

    dataset_bytes = load_dataset_stats(manifest)
    programming = linguist.programming_languages()
    linguist_names = set(linguist.load_languages())

    db = duckdb.connect()
    load_tables(db, sample_numbers, programming)

    read_numbers = [row[0] for row in db.execute("SELECT DISTINCT shard FROM repos ORDER BY shard").fetchall()]
    if read_numbers != expected_numbers:
        raise SystemExit(f"metadata covers shards {read_numbers}, expected {expected_numbers}. Run read_metadata.py.")

    report = Report()
    report_totals(db, report, manifest, dataset_bytes)
    report_language_mix(db, report, dataset_bytes, linguist_names)
    report_sizes(db, report, manifest)
    report_ordering_within_shards(db, report)
    report_ordering_across_shards(db, report, SHUFFLE_SEED)
    report_repeated_paths(db, report)
    report.save(REPORT_FILE)
    print(f"\nwrote {REPORT_FILE}")


if __name__ == "__main__":
    main()
