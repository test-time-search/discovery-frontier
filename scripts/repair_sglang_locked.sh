#!/bin/bash
# Rebuild only the editable SGLang package in an owned, otherwise matching environment.
set -Eeuo pipefail
if (( $# )); then
  echo 'Usage: bash scripts/repair_sglang_locked.sh' >&2
  exit 2
fi
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_DIR/scripts/setup_cache_paths.sh"
cd "$PROJECT_DIR"
ENV_PREFIX="$MAMBA_ROOT_PREFIX/envs/$SLIME_ENV_NAME"
PYTHON_BIN="$ENV_PREFIX/bin/python"
MARKER="$DEPS_ROOT/preflight-environment-ready.json"
REPORT="$DEPS_ROOT/snapshot-verification.json"
exec 9>"$DEPS_ROOT/environment.lock"
flock -n 9 || { echo 'Environment is locked by another setup/preflight.' >&2; exit 2; }
exec 7>"$MAMBA_ROOT_PREFIX/.discovery-frontier-$SLIME_ENV_NAME.lock"
flock -n 7 || { echo 'Environment prefix is locked.' >&2; exit 2; }
owner="$(python3 -I scripts/config/check_bridge_env_owner.py "$ENV_PREFIX" "$DEPS_ROOT" "$SLIME_ENV_NAME" "$MARKER")"
[[ "$owner" == 1 && -f "$MARKER" ]] || { echo 'Repair requires an owned ready environment.' >&2; exit 2; }
export LD_LIBRARY_PATH="$ENV_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
for name in resolved-environment.txt resolved-environment.txt.sha256; do
  cmp "environments/$name" "$DEPS_ROOT/$name"
done
# Validate every other distribution, checkout, overlay and dependency before writing.
CUDA_HOME="$("$PYTHON_BIN" - "$MARKER" "$SCRATCH_BASE" <<'PY'
from pathlib import Path
import hashlib, json, sys
from tools.verify_environment import inspect
path, scratch = map(Path, sys.argv[1:])
marker = json.loads(path.read_text())
manifest = path.parent / 'resolved-environment.txt'
if (marker['status'] != 'ready_for_bridge060_preflight'
        or Path(marker['resolved_environment']['manifest']).resolve() != manifest.resolve()
        or marker['resolved_environment']['sha256'] != hashlib.sha256(manifest.read_bytes()).hexdigest()):
    sys.exit('Repair requires a ready environment with a matching manifest')
before = inspect(Path('environments'), scratch)
if set(before['packages']) - {'sglang'} or any(v for k, v in before.items() if k not in {'packages', 'status'}):
    sys.exit(f'Refusing repair due to unrelated drift: {before}')
print(marker['cuda_header_contract']['cuda_home'])
PY
)"
export CUDA_HOME
test -x "$CUDA_HOME/bin/nvcc"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
"$PYTHON_BIN" tools/install_sglang_locked.py --snapshot environments --scratch "$SCRATCH_BASE"
verification="$(mktemp "$DEPS_ROOT/.repair-verification.XXXXXXXX")"
imports="$(mktemp "$DEPS_ROOT/.repair-imports.XXXXXXXX")"
"$PYTHON_BIN" tools/verify_environment.py --snapshot environments --scratch "$SCRATCH_BASE" > "$verification"
new_marker="$(mktemp "$DEPS_ROOT/.repair-marker.XXXXXXXX")"
if [[ -f "$REPORT" && ! -e "$REPORT.before-sglang-repair" ]]; then
  cp -p "$REPORT" "$REPORT.before-sglang-repair"
fi
"$PYTHON_BIN" - "$MARKER" "$new_marker" <<'PY'
from importlib.metadata import version
import json
from pathlib import Path
import shutil, sys
path = Path(sys.argv[1])
marker = json.loads(path.read_text())
backup = path.with_name(path.name + '.before-sglang-repair')
if not backup.exists():
    shutil.copy2(path, backup)
marker['versions']['sglang'] = version('sglang')
Path(sys.argv[2]).write_text(json.dumps(marker, indent=2, sort_keys=True) + '\n')
PY
PATH="$ENV_PREFIX/bin:$PATH" timeout 240 "$PYTHON_BIN" tools/check_environment_imports.py \
  --ready-marker "$new_marker" > "$imports"
mv -T "$new_marker" "$MARKER"
mv -T "$verification" "$REPORT"
mv -T "$imports" "$DEPS_ROOT/cpu-imports-verification.json"
echo "SGLang repair, environment verification and CPU imports passed."
