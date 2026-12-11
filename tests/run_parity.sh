#!/usr/bin/env bash
# End-to-end parity: villa's official infer.py (needs vc_reader) vs ink_infer_lite.py.
# Usage: tests/run_parity.sh <python> <villa> <surface.zarr> <checkpoint.pth> <work_dir>
set -euo pipefail
PY=$1; VILLA=$2; ZARR=$3; CKPT=$4; WORK=$5
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK"
status=0
run_case() {
  local name=$1; shift
  "$PY" "$HERE/run_official.py" "$VILLA" "$ZARR" "$CKPT" "$WORK/official_$name.tif" \
      --device cpu --no-compile --batch-size 4 --num-workers 0 "$@" > "$WORK/official_$name.txt" 2>&1
  "$PY" "$HERE/../ink_infer_lite.py" "$ZARR" "$CKPT" "$WORK/lite_$name.tif" --villa "$VILLA" \
      --backend torch --batch-size 8 --no-previews "$@" > "$WORK/lite_$name.txt" 2>&1
  printf '%-22s ' "$name"
  "$PY" "$HERE/compare_tifs.py" "$WORK/official_$name.tif" "$WORK/lite_$name.tif" 0 || status=1
}
run_case full
run_case roi --roi 100 500 200 800
run_case reverse --direction reverse
run_case short_window --layer-start 2 --layer-end 15
run_case stride96 --stride 96
run_case no_overlap --overlap 0
exit $status
