#!/usr/bin/env bash
# Cron entrypoint. Argument: an explicit list of absolute run directories, one per line.
# Keep this list limited to reviewed runs; do not run concurrently with manual rollback/migration.
set -uo pipefail
if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo "usage: $0 /absolute/path/to/reviewed-runs.txt" >&2
    exit 2
fi
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
log_dir="$repo_root/logs/checkpoint_cleanup"
mkdir -p -- "$log_dir"
exec 9>"$log_dir/batch.lock"
/usr/bin/flock -n 9 || exit 0
failures=0
checked=0
while IFS= read -r run_dir || [[ -n "$run_dir" ]]; do
    [[ -z "$run_dir" || "$run_dir" == \#* ]] && continue
    if [[ "$run_dir" != /* ]]; then
        echo "refusing non-absolute run directory: $run_dir" >&2
        failures=$((failures + 1))
        continue
    fi
    # A run deliberately migrated/removed after completion is no longer in scope.
    [[ ! -e "$run_dir" && ! -L "$run_dir" ]] && continue
    checked=$((checked + 1))
    /usr/bin/python3 -u "$repo_root/tools/prune_tt_checkpoints.py" --run-dir "$run_dir" --apply || failures=$((failures + 1))
done < "$1"
printf '%s host=%s pid=%s ppid=%s checked=%s failures=%s\n' \
    "$(date --iso-8601=seconds)" "$(hostname)" "$$" "$PPID" "$checked" "$failures" | tee "$log_dir/last-check.txt"
(( failures == 0 ))
