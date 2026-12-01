#!/usr/bin/env bash
# Merge split QRISP archives (<name>.z01 [.z02 ...] + <name>.zip) and extract them into
# data/qrisp/, skipping the 270p / 360p folders (we only use 540p -> 1080p).
# Layout afterwards: docs/data_conventions.md (training scenes in data/qrisp/<Scene>/, test
# scenes in data/qrisp/TestSet/<Scene>/).
#
#   bash scripts/extract_qrisp.sh ~/Downloads                 # every <name>.zip in that folder
#   bash scripts/extract_qrisp.sh ~/Downloads seaport scififacility
#
# Needs Info-ZIP zip/unzip (preinstalled on macOS and most Linux). A split archive is first
# merged into a temporary <name>_merged.zip next to its parts (needs that much free space),
# deleted after extraction. The downloaded archives are kept. Scenes already in data/qrisp/
# are skipped.
set -u
ARC=${1:?usage: extract_qrisp.sh <archive dir> [name ...]}
shift
DATA=${QRISP_DATA_DIR:-"$(cd "$(dirname "$0")/.." && pwd)/data"}     # override for testing
OUT="$DATA/qrisp"
STAGE="$DATA/.qrisp_extract"
mkdir -p "$OUT/TestSet"
if [ $# -gt 0 ]; then names=("$@"); else
  names=(); for z in "$ARC"/*.zip; do b=$(basename "$z" .zip); [[ $b == *_merged ]] || names+=("$b"); done
fi
for name in "${names[@]}"; do
  zipf="$ARC/$name.zip"
  [ -f "$zipf" ] || { echo "missing $zipf"; continue; }
  if [ -f "$ARC/$name.z01" ]; then
    echo "[$(date +%T)] merging $name (split)"
    zip -q -s 0 "$zipf" --out "$ARC/${name}_merged.zip" || { echo "MERGE FAILED $name"; continue; }
    zipf="$ARC/${name}_merged.zip"
  fi
  echo "[$(date +%T)] extracting $name"
  rm -rf "$STAGE"; mkdir -p "$STAGE"
  unzip -q -o "$zipf" -x '*/270p/*' '*/360p/*' -d "$STAGE" || echo "UNZIP FAILED $name"
  [[ $zipf == *_merged.zip ]] && rm -f "$zipf"
  # archives contain QRISP/<Scene>/ or QRISP/TestSet/<Scene>/
  for top in "$STAGE"/*/; do
    for d in "$top"*/; do
      if [ "$(basename "$d")" = TestSet ]; then
        for t in "$d"*/; do
          [ -e "$OUT/TestSet/$(basename "$t")" ] && { echo "exists, skipped: TestSet/$(basename "$t")"; continue; }
          mv "$t" "$OUT/TestSet/"
        done
      else
        [ -e "$OUT/$(basename "$d")" ] && { echo "exists, skipped: $(basename "$d")"; continue; }
        mv "$d" "$OUT/"
      fi
    done
  done
  rm -rf "$STAGE"
done
echo "[$(date +%T)] done"; du -sh "$OUT"
