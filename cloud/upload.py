"""Copy what scoring needs from data/ to the two Modal volumes.

Rules:
- bloom-training gets each arm's training partitions, training and probe queries, and the dev samples
  with their training and probe queries. No test queries of any kind.
- bloom-heldout gets the held-out partitions and test queries.
- bloom-agent gets only the partitions each arm trains on, and the dev samples: what the Claude Code
  agent may study (T12). No queries, answers or boundaries, so its sandbox can't read them.
- Each query folder's manifest goes wherever its queries go, since the scorer checks against it.
- wikipedia_train and code_train stay local: the arms use the evolution samples.

A file already on the volume at the same size is skipped. A batch only takes effect once it has
finished, so a stopped upload leaves no partial files. Afterwards every file's size on the volume is
checked against the local file; the scorer checks the query files' checksums whenever it loads them.

Usage, from the repo root (worktrees have no data/, so set BLOOM_DATA to the main checkout's):
  uv run python cloud/upload.py --dry-run
  uv run python cloud/upload.py [--dev-only]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import modal

DATA = Path(os.environ.get("BLOOM_DATA", Path(__file__).resolve().parent.parent / "data"))
DATASETS = ("wikipedia", "theStack")


def files_to_upload(data: Path, dev_only: bool) -> dict[str, list[Path]]:
    """The local files of each volume. Their path below data/ is their path on the volume."""
    volumes: dict[str, set[Path]] = {"bloom-training": set(), "bloom-heldout": set(), "bloom-agent": set()}
    for dataset in DATASETS:
        for folder_name in ("queries_dev",) if dev_only else ("queries_250kb", "queries_dev"):
            folder = data / dataset / folder_name
            partitions = data / dataset / "partitions_250kb"
            manifest = json.loads((folder / "manifest.json").read_text())
            for workload, partition_set in manifest["partition_sets"].items():
                is_test = workload.endswith("_test")
                if is_test and folder_name == "queries_dev":
                    continue
                target = volumes["bloom-heldout" if is_test else "bloom-training"]
                target.update({folder / f"{workload}.parquet", folder / "manifest.json",
                               partitions / "boundaries" / f"{partition_set}.parquet",
                               *(partitions / partition_set).glob("*.parquet")})
                if workload.endswith("_train"):
                    volumes["bloom-agent"].update((partitions / partition_set).glob("*.parquet"))
    return {name: sorted(files) for name, files in volumes.items() if files}


def upload(name: str, files: list[Path], data: Path) -> None:
    volume = modal.Volume.from_name(name, create_if_missing=True)
    sizes = {f"/{path.relative_to(data)}": path.stat().st_size for path in files}
    present = {f"/{entry.path.lstrip('/')}": entry.size for entry in volume.listdir("/", recursive=True)}
    missing = [path for path in files if present.get(f"/{path.relative_to(data)}") != path.stat().st_size]
    print(f"{name}: {len(files) - len(missing)} files already there, uploading {len(missing)}")
    if missing:
        with volume.batch_upload(force=True) as batch:
            for path in missing:
                batch.put_file(str(path), f"/{path.relative_to(data)}")

    present = {f"/{entry.path.lstrip('/')}": entry.size for entry in volume.listdir("/", recursive=True)}
    wrong = [path for path, size in sizes.items() if present.get(path) != size]
    if wrong:
        raise RuntimeError(f"{name}: {len(wrong)} files differ from the local ones, such as {wrong[0]}")
    print(f"{name}: {len(sizes)} files, {sum(sizes.values()) / 1e9:.2f} GB, sizes match")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-only", action="store_true", help="only the dev samples, for testing")
    parser.add_argument("--dry-run", action="store_true", help="list what would go where, without Modal")
    args = parser.parse_args()
    for name, files in files_to_upload(DATA, args.dev_only).items():
        if args.dry_run:
            top = sorted({str(path.relative_to(DATA).parent) for path in files})
            print(f"{name}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB")
            print("  " + "\n  ".join(top))
        else:
            upload(name, files, DATA)


if __name__ == "__main__":
    main()
