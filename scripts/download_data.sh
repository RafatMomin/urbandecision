#!/usr/bin/env bash
# Download NYC TLC Yellow Taxi trip records + taxi zone lookup/shapefile.
# Re-runnable: finished files are skipped (download goes to *.part, then renamed).
#
#   bash scripts/download_data.sh            # default months
#   MONTHS="2024-03 2024-04" bash scripts/download_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."

RAW=data/raw
mkdir -p "$RAW"
BASE=https://d37ci6vzurychx.cloudfront.net
# Training window: Mar + Apr 2024. Unseen month for zero-shot temporal test: Jul 2024 (includes July 4th).
MONTHS=${MONTHS:-"2024-03 2024-04 2024-07"}

fetch() {  # url dest
  if [ -f "$2" ]; then echo "skip  $2"; return; fi
  echo "fetch $1"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$2.part" "$1"
  mv "$2.part" "$2"
}

for m in $MONTHS; do
  fetch "$BASE/trip-data/yellow_tripdata_${m}.parquet" "$RAW/yellow_tripdata_${m}.parquet"
done
fetch "$BASE/misc/taxi_zone_lookup.csv" "$RAW/taxi_zone_lookup.csv"
fetch "$BASE/misc/taxi_zones.zip" "$RAW/taxi_zones.zip"
if [ -z "$(find "$RAW/taxi_zones" -name '*.shp' 2>/dev/null)" ]; then
  mkdir -p "$RAW/taxi_zones"
  python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$RAW/taxi_zones.zip" "$RAW/taxi_zones"
fi
echo "done: $(ls $RAW)"
