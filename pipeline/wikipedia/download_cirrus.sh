#!/usr/bin/env bash
# Step 1: download one snapshot of the CirrusSearch enwiki_content index dump.
#
# Wikimedia keeps these snapshots only for a short time, so the files in data/wikipedia/raw/
# are the archive: read-only, and not something to download again. This script records how
# they were obtained. Wikimedia publishes sizes but no checksums, so the sizes are checked
# against the listing, and SHA256SUMS records the files as received.
#
# Resumable: files whose size already matches the listing are skipped.
# Usage: pipeline/wikipedia/download_cirrus.sh 20260906
set -euo pipefail

SNAPSHOT="$1"
BASE="https://dumps.wikimedia.org/other/cirrus_search_index/${SNAPSHOT}/index_name=enwiki_content"
DEST="$(cd "$(dirname "$0")/../.." && pwd)/data/wikipedia/raw/cirrus/${SNAPSHOT}"
mkdir -p "$DEST"
cd "$DEST"

# The listing records file names, sizes and dates (provenance for the thesis).
# It is served with CRLF line endings, so strip the \r before parsing sizes.
curl -fsSL "$BASE/" -o listing.html
grep -E 'json\.bz2</a>' listing.html \
  | tr -d '\r' \
  | awk '{match($0, /href="[^"]+"/); print substr($0, RSTART + 6, RLENGTH - 7), $NF}' \
  > expected.txt
echo "$(date '+%F %T') start: $(wc -l < expected.txt | tr -d ' ') files"

download_one() {
  local name="$1" size="$2" have
  for attempt in 1 2 3 4 5; do
    have=$([ -f "$name" ] && wc -c < "$name" | tr -d ' ' || echo 0)
    [ "$have" = "$size" ] && break
    curl -fsSL -C - -o "$name" "$BASE/$name" || sleep 15
  done
  have=$([ -f "$name" ] && wc -c < "$name" | tr -d ' ' || echo 0)
  if [ "$have" = "$size" ]; then
    echo "$(date '+%F %T') ok $name"
  else
    echo "$(date '+%F %T') FAILED $name (have $have of $size bytes)"
  fi
}
export -f download_one
export BASE

# Two parallel connections, to stay polite to the Wikimedia dump servers.
xargs -P 2 -L 1 bash -c 'download_one "$1" "$2"' _ < expected.txt

ok=0
total=0
while read -r name size; do
  total=$((total + 1))
  if [ -f "$name" ] && [ "$(wc -c < "$name" | tr -d ' ')" = "$size" ]; then
    ok=$((ok + 1))
  fi
done < expected.txt
echo "$(date '+%F %T') finished: $ok of $total files match the listing"

shasum -a 256 *.json.bz2 listing.html expected.txt | sort -k 2 > SHA256SUMS
