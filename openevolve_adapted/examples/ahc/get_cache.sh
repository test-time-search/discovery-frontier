#!/bin/bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../../scripts/config/site_env.sh"
SAVE_PATH="${SAVE_PATH:-${DISCOVERY_DATA_ROOT}}"
target="${AHC_CACHE_DIR:-${ALE_BENCH_CACHE:-${SAVE_PATH}/ahc_cache}}"
if [[ "$target" != /* || "$target" == / ]]; then
    echo 'AHC_CACHE_DIR must be an absolute cache directory' >&2
    exit 1
fi

parent="$(dirname "$target")"
mkdir -p "$parent"
stage="$(mktemp -d "$parent/.ahc-cache.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
curl --disable --proto '=https' --proto-redir '=https' --fail --location --show-error --silent \
    --output "$stage/cache.zip" \
    'https://drive.google.com/uc?export=download&id=1bA044QSbhsQWLjgs467ygoCpoxH3NevD'
python3 "$SCRIPT_DIR/publish_cache.py" "$stage/cache.zip" "$target"
