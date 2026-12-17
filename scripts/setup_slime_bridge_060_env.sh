#!/bin/bash
# Build the shared Megatron Bridge 0.6.0 environment for Qwen3-8B / Qwen3.8-27B.
#
# Source checkouts and native build products live under DEPS_ROOT.

set -Eeuo pipefail
trap 'echo "[bridge060-build] ERROR line=${LINENO} command=${BASH_COMMAND} exit=$?" >&2' ERR

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/config/site_env.sh"
readonly EXPECTED_ENV_NAME="${SLIME_ENV_NAME}"
readonly BRIDGE_COMMIT="0f113aba4bf625ab31c3a99f771ee24aa97d6dfd"
readonly MCORE_COMMIT="cd4afffa648426a959dc7cb1e24b5ce7d0c3ff54"
readonly SGLANG_COMMIT="1cf2b8c54d81802abc15dcf23a29b9cc687bc01e"
readonly TE_COMMIT="4329ff84bfbdaa778a33cba02a15fb0807c64689"
readonly RAY_VERSION="2.55.1"
readonly SGLANG_ROUTER_VERSION="0.3.2"
readonly EXPECTED_CUDA_RELEASE="12.9"
readonly CUDA_WHEEL_TAG="cu129"
readonly RUNTIME_POLICY_SCHEMA="bridge060_text_runtime_cu129_v10"
readonly RESOLVED_MANIFEST_SCHEMA="bridge060_resolved_environment_v8"
readonly EXPECTED_OVERLAY_PYPROJECT_SHA256="93863f01584950155e2db2c4ec5d1c07219fb30357c41164fa215095d2bd9147"
readonly EXPECTED_OVERLAY_UV_LOCK_SHA256="c0cb0a2dfc909a29dde9ca1a57e96c5d57a7a437416af15f9de164b59454ce34"
readonly EXPECTED_SGLANG_OVERLAY_PYPROJECT_SHA256="8abd08396fd80c215f16b268c008cfc117aa52577a9b28cca5a625502e7fc5df"
readonly PYTORCH_CU129_INDEX="https://download.pytorch.org/whl/cu129"
readonly SGLANG_CU129_INDEX="https://docs.sglang.ai/whl/cu129/"
readonly NVIDIA_INDEX="https://pypi.nvidia.com"

ENV_NAME="${EXPECTED_ENV_NAME}"
BRIDGE_ROOT="${DEPS_ROOT}/Megatron-Bridge"
MCORE_ROOT="${BRIDGE_ROOT}/3rdparty/Megatron-LM"
SGLANG_ROOT="${DEPS_ROOT}/sglang"
READY_MARKER="${READY_MARKER:-${DEPS_ROOT}/preflight-environment-ready.json}"
LOCK_EXPORT="${DEPS_ROOT}/bridge-runtime-lock.txt"
OVERLAY_PATCH="${DEPS_ROOT}/bridge-text-runtime-overlay.patch"
SGLANG_OVERLAY_PATCH="${DEPS_ROOT}/sglang-cu129-runtime-overlay.patch"
CU129_CONSTRAINTS="${DEPS_ROOT}/cu129-runtime-constraints.txt"
RESOLVED_MANIFEST="${DEPS_ROOT}/resolved-environment.txt"
RESOLVED_MANIFEST_SHA="${RESOLVED_MANIFEST}.sha256"
TMS_TOOL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/tools/bridge060_tms.py"

export MAMBA_ROOT_PREFIX
export PYTHONNOUSERSITE=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH_BASE}/.cache/uv/${ENV_NAME}}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${SCRATCH_BASE}/.cache/pip/${ENV_NAME}}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export NVTE_FRAMEWORK="${NVTE_FRAMEWORK:-pytorch}"
# NCCL-EP is an optional MoE dispatcher for EP>1. This phase-1 environment is
# fixed to dense Qwen with EP=1, while the cu129 Torch NCCL headers are older
# than the NCCL-EP source bundled by the pinned Transformer Engine commit.
export NVTE_WITH_NCCL_EP=0
export MAX_JOBS="${MAX_JOBS:-64}"
# Compile the pinned TMS source for the same CUDA major.
export TMS_CUDA_MAJOR=12
unset PYTHONPATH

mkdir -p "${DEPS_ROOT}" "${MAMBA_ROOT_PREFIX}" "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}"

if ! command -v flock >/dev/null 2>&1; then
  echo "ERROR: flock is required to serialize environment setup and preflight." >&2
  exit 2
fi
exec 9>"${DEPS_ROOT}/environment.lock"
if ! flock -n 9; then
  echo "ERROR: another Bridge 0.6.0 setup/preflight process holds ${DEPS_ROOT}/environment.lock." >&2
  exit 2
fi

# A different DEPS_ROOT can select the same micromamba prefix. Coordinate by
# prefix as well as the dependency-directory lock shared with running jobs.
if [[ "$ENV_NAME" == base ]]; then
  echo "ERROR: the micromamba base environment cannot be used for this build." >&2
  exit 2
fi
exec 7>"${MAMBA_ROOT_PREFIX}/.discovery-frontier-${ENV_NAME}.lock"
if ! flock -n 7; then
  echo "ERROR: setup is already using the ${ENV_NAME} environment prefix." >&2
  exit 2
fi
prefix_path="${MAMBA_ROOT_PREFIX}/envs/${ENV_NAME}"
if [[ -L "$prefix_path" ]]; then
  echo "ERROR: the requested environment prefix is a symbolic link: $prefix_path" >&2
  exit 2
fi
ENV_PREFIX="$(realpath -m -- "$prefix_path")"
owner_file="${ENV_PREFIX}/.discovery-frontier-owner"
record_owner() {
  local record_tmp
  record_tmp="$(mktemp "${owner_file}.XXXXXXXX")"
  printf '%s\n' "$ENV_PREFIX" "$(realpath -- "$DEPS_ROOT")" > "$record_tmp"
  mv -T -- "$record_tmp" "$owner_file"
}
ENV_EXISTS="$(python3 -I "$REPO_ROOT/scripts/config/check_bridge_env_owner.py" \
  "$ENV_PREFIX" "$DEPS_ROOT" "$ENV_NAME" "$READY_MARKER")"

readonly LOCK_DIR="${REPO_ROOT}/environments"
readonly VERIFIER="${REPO_ROOT}/tools/verify_environment.py"
python3 -I "$VERIFIER" --snapshot "$LOCK_DIR" --check-lock >&2

# Check the build policy even if the lock and its checksum were changed together.
for header in \
  "# schema=${RESOLVED_MANIFEST_SCHEMA}" \
  "# bridge_commit=${BRIDGE_COMMIT}" \
  "# mcore_commit=${MCORE_COMMIT}" \
  "# sglang_commit=${SGLANG_COMMIT}" \
  "# transformer_engine_commit=${TE_COMMIT}" \
  "# runtime_policy_schema=${RUNTIME_POLICY_SCHEMA}" \
  "# cuda_release=${EXPECTED_CUDA_RELEASE}" \
  "# cuda_wheel_tag=${CUDA_WHEEL_TAG}" \
  "# nvidia_nccl_cu12=2.29.7" \
  "# nvidia_cudnn_cu12=9.20.0.48" \
  "# anyio=4.14.2" \
  "# anyio_owner=sglang_runtime" \
  "# ray=${RAY_VERSION}" \
  "# ray_extra=default" \
  "# sglang_router=${SGLANG_ROUTER_VERSION}" \
  "# qwen_vl_utils=excluded" \
  "# av=excluded" \
  "# te_nccl_header_injection=command_scoped_cpath" \
  "# te_cudnn_header_injection=command_scoped_cpath" \
  "# te_cuda_header_injection=command_scoped_cpath" \
  "# te_build_cpath_order=nccl_wheel_then_cudnn_wheel_then_cuda_toolkit" \
  "# cuda_toolkit_include_policy=targets_arch_linux_then_root" \
  "# cuda_toolkit_header_version=12090" \
  "# python=3.12"
do
  if ! grep -Fxq "$header" "$LOCK_DIR/resolved-environment.txt"; then
    echo "ERROR: repository lock disagrees with the build policy: $header" >&2
    exit 2
  fi
done

PYTHON_BIN="${ENV_PREFIX}/bin/python"
verify_training_environment() {
  local report imports
  report="$(mktemp "$DEPS_ROOT/.verification.XXXXXXXX")"
  imports="$(mktemp "$DEPS_ROOT/.imports.XXXXXXXX")"
  if ! "$PYTHON_BIN" "$VERIFIER" --snapshot "$LOCK_DIR" --scratch "$SCRATCH_BASE" > "$report"; then
    cat "$report" >&2
    echo 'ERROR: installed environment differs from the lock. Inspect drift before repair or rebuild in unused storage.' >&2
    return 1
  fi
  PATH="$(dirname "$PYTHON_BIN"):$PATH" CUDA_VISIBLE_DEVICES='' timeout 240 "$PYTHON_BIN" \
    "$REPO_ROOT/tools/check_environment_imports.py" --ready-marker "$1" > "$imports"
  mv -T "$report" "$DEPS_ROOT/snapshot-verification.json"
  mv -T "$imports" "$DEPS_ROOT/cpu-imports-verification.json"
  echo "[bridge060-build] training lock and native imports verified" >&2
}

# An existing prefix is never a fresh build target, including after an interruption.
if [[ "$ENV_EXISTS" == 1 ]]; then
  if [[ ! -x "$PYTHON_BIN" || ! -f "$READY_MARKER" ]]; then
    echo "ERROR: incomplete environment. Select a fresh SCRATCH_BASE for a rebuild." >&2
    exit 2
  fi
  for name in resolved-environment.txt resolved-environment.txt.sha256; do
    if [[ -L "$DEPS_ROOT/$name" ]] || ! cmp -s "$LOCK_DIR/$name" "$DEPS_ROOT/$name"; then
      echo "ERROR: $DEPS_ROOT/$name differs from the repository lock. Rebuild in unused storage." >&2
      exit 2
    fi
  done
elif [[ -e "$READY_MARKER" || -L "$READY_MARKER" || "${BRIDGE060_TMS_ONLY:-0}" == 1 || "${BRIDGE060_APEX_ONLY:-0}" == 1 ]]; then
  echo "ERROR: a ready marker or maintenance request requires its original environment." >&2
  exit 2
fi

# Existing ready environments take this path without any pip sync, checkout
# changes, new environment creation, or package resolution.
case "${BRIDGE060_TMS_ONLY:-0}" in
  0|1) ;;
  *) echo "ERROR: BRIDGE060_TMS_ONLY must be 0 or 1." >&2; exit 2 ;;
esac
case "${BRIDGE060_APEX_ONLY:-0}" in
  0|1) ;;
  *) echo "ERROR: BRIDGE060_APEX_ONLY must be 0 or 1." >&2; exit 2 ;;
esac
if [ "${BRIDGE060_TMS_ONLY:-0}" = 1 ] && [ "${BRIDGE060_APEX_ONLY:-0}" = 1 ]; then
  echo "ERROR: select one package update per invocation." >&2
  exit 2
fi
if [ "${BRIDGE060_APEX_ONLY:-0}" = 1 ]; then
  "$PYTHON_BIN" "$TMS_TOOL" update --component apex --ready-marker "$READY_MARKER"
  verify_training_environment "$READY_MARKER"
  exit 0
fi
if [ "${BRIDGE060_TMS_ONLY:-0}" = 1 ]; then
  "$PYTHON_BIN" "$TMS_TOOL" update --ready-marker "$READY_MARKER"
  verify_training_environment "$READY_MARKER"
  exit 0
fi

if [ -f "${READY_MARKER}" ]; then
  python3 -I - "$READY_MARKER" "$RESOLVED_MANIFEST" <<'PY'
import hashlib, json, sys
from pathlib import Path
marker, manifest = map(Path, sys.argv[1:])
data = json.loads(marker.read_text())
resolved = data.get("resolved_environment", {})
if (data.get("status") != "ready_for_bridge060_preflight"
        or resolved.get("sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest()
        or Path(resolved.get("manifest", "")).resolve() != manifest.resolve()):
    sys.exit("ERROR: environment is not ready or refers to a different manifest. Inspect before repair.")
PY
  verify_training_environment "$READY_MARKER"
  PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/scripts/setup_cpu_scientific.sh"
  echo "[bridge060-build] reusing $ENV_PREFIX"
  exit 0
fi

for path in "$BRIDGE_ROOT" "$SGLANG_ROOT" "$RESOLVED_MANIFEST" "$RESOLVED_MANIFEST_SHA" \
            "$LOCK_EXPORT" "$OVERLAY_PATCH" "$SGLANG_OVERLAY_PATCH" "$CU129_CONSTRAINTS"; do
  if [[ -e "$path" || -L "$path" ]]; then
    echo "ERROR: refusing to overwrite $path. Choose unused storage for a fresh build." >&2
    exit 2
  fi
done

MAMBA_EXE="$(discovery_find_micromamba)"
export MAMBA_EXE
if ! command -v git >/dev/null 2>&1; then
  echo "ERROR: git is required." >&2
  exit 2
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc is required; load the CUDA 12.9 module first." >&2
  exit 2
fi

NVCC_RELEASE="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | tail -n 1)"
if [ "${NVCC_RELEASE}" != "${EXPECTED_CUDA_RELEASE}" ]; then
  echo "ERROR: CUDA ${EXPECTED_CUDA_RELEASE} is required; nvcc reports ${NVCC_RELEASE:-unknown}." >&2
  exit 2
fi
NVCC_BIN="$(readlink -f "$(command -v nvcc)")"
DETECTED_CUDA_HOME="$(dirname "$(dirname "${NVCC_BIN}")")"
if [ -n "${CUDA_HOME:-}" ] && [ "$(readlink -f "${CUDA_HOME}")" != "${DETECTED_CUDA_HOME}" ]; then
  echo "ERROR: CUDA_HOME=${CUDA_HOME} does not match nvcc at ${NVCC_BIN}." >&2
  exit 2
fi
export CUDA_HOME="${DETECTED_CUDA_HOME}"

resolve_cuda_toolkit_include() {
  local target_triple
  local candidate
  local resolved
  target_triple="$(uname -m)-linux"
  for candidate in \
    "${CUDA_HOME}/targets/${target_triple}/include" \
    "${CUDA_HOME}/include"
  do
    if [ ! -f "${candidate}/cuda_runtime_api.h" ] || [ ! -f "${candidate}/cuda.h" ]; then
      continue
    fi
    resolved="$(readlink -f "${candidate}")"
    case "${resolved}" in
      "${CUDA_HOME}"/*)
        printf '%s\n' "${resolved}"
        return 0
        ;;
      *)
        echo "ERROR: CUDA include path resolves outside CUDA_HOME: ${resolved}" >&2
        return 2
        ;;
    esac
  done
  echo "ERROR: cuda_runtime_api.h and cuda.h were not found under CUDA_HOME=${CUDA_HOME}." >&2
  return 2
}

CUDA_TOOLKIT_INCLUDE_DIR="$(resolve_cuda_toolkit_include)"


cp "$LOCK_DIR/resolved-environment.txt" "$LOCK_DIR/resolved-environment.txt.sha256" "$DEPS_ROOT/"
{
  printf '%s\n' \
    "torch==2.13.0+cu129" \
    "torchvision==0.28.0+cu129" \
    "torchaudio==2.11.0+cu129" \
    "torchcodec==0.15.0+cu129" \
    "cuda-python==12.9.7" \
    "nvidia-nccl-cu12==2.29.7" \
    "nvidia-cudnn-cu12==9.20.0.48" \
    "ray==${RAY_VERSION}" \
    "sgl-deep-ep==0.1.1+cu129" \
    "sgl-deep-gemm==0.1.5.post3+cu129" \
    "sglang-kernel==0.4.6.post1+cu129" \
    "sglang-router==${SGLANG_ROUTER_VERSION}" \
    "anyio==4.14.2"
} >"${CU129_CONSTRAINTS}"

ensure_checkout() {
  local name="$1" url="$2" commit="$3" target="$4"
  echo "[bridge060-build] cloning $name"
  git clone --filter=blob:none --no-checkout "$url" "$target"
  git -C "$target" fetch --no-tags origin "$commit"
  git -C "$target" checkout --detach "$commit"
  if [ "$(git -C "${target}" rev-parse HEAD)" != "${commit}" ]; then
    echo "ERROR: ${name} is not at the required commit ${commit}." >&2
    exit 2
  fi
}

ensure_checkout \
  "Megatron Bridge" \
  "https://github.com/NVIDIA-NeMo/Megatron-Bridge.git" \
  "${BRIDGE_COMMIT}" \
  "${BRIDGE_ROOT}"

git -C "${BRIDGE_ROOT}" submodule update --init --recursive 3rdparty/Megatron-LM
if [ "$(git -C "${MCORE_ROOT}" rev-parse HEAD)" != "${MCORE_COMMIT}" ]; then
  echo "ERROR: Megatron Core submodule does not match ${MCORE_COMMIT}." >&2
  exit 2
fi
if [ -n "$(git -C "${MCORE_ROOT}" status --porcelain)" ]; then
  echo "ERROR: Megatron Core checkout is dirty: ${MCORE_ROOT}" >&2
  exit 2
fi

ensure_checkout \
  "SGLang" \
  "https://github.com/sgl-project/sglang.git" \
  "${SGLANG_COMMIT}" \
  "${SGLANG_ROOT}"

set_sglang_overlay() {
  local mode="$1"
  "${PYTHON_FOR_OVERLAY:-python3}" - "${SGLANG_ROOT}" "${mode}" <<'PY'
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
mode = sys.argv[2]
path = root / "python" / "pyproject.toml"
base = subprocess.check_output(
    ["git", "-C", str(root), "show", "HEAD:python/pyproject.toml"], text=True
)
replacements = (
    ('  "cuda-python>=13.0",\n', '  "cuda-python>=12,<13",\n'),
    (
        '  "flashinfer_python[cu13]==0.6.17", # keep it aligned with jit-cache version in Dockerfile\n',
        '  "flashinfer_python[cu12]==0.6.17", # keep it aligned with jit-cache version in Dockerfile\n',
    ),
    ('  "humming-kernels[cu13]==0.1.10",\n', '  "humming-kernels[cu12]==0.1.10",\n'),
    ('  "nvidia-cutlass-dsl[cu13]==4.6.2",\n', '  "nvidia-cutlass-dsl==4.6.2",\n'),
)
overlay = base
for old, new in replacements:
    if overlay.count(old) != 1:
        raise SystemExit(f"expected exactly one SGLang CUDA dependency line: {old.rstrip()}")
    overlay = overlay.replace(old, new, 1)

current = path.read_text()
if current not in (base, overlay):
    raise SystemExit(
        "SGLang python/pyproject.toml has changes beyond the approved cu129 overlay"
    )
if mode == "restore":
    path.write_text(base)
elif mode == "apply":
    path.write_text(overlay)
else:
    raise SystemExit(f"unknown SGLang overlay mode: {mode}")
PY
}

# A prior build may leave only the approved SGLang cu129 metadata overlay.
# Restore the exact commit, reject any other changes, then reapply and attest it.
set_sglang_overlay restore
SGLANG_STATUS="$(git -C "${SGLANG_ROOT}" status --porcelain)"
if [ -n "${SGLANG_STATUS}" ]; then
  echo "ERROR: unexpected tracked changes in the SGLang checkout before overlay:" >&2
  printf '%s\n' "${SGLANG_STATUS}" >&2
  exit 2
fi
set_sglang_overlay apply
SGLANG_STATUS="$(git -C "${SGLANG_ROOT}" status --porcelain)"
if [ "${SGLANG_STATUS}" != " M python/pyproject.toml" ]; then
  echo "ERROR: unexpected tracked changes in the SGLang checkout:" >&2
  printf '%s\n' "${SGLANG_STATUS}" >&2
  exit 2
fi
CANONICAL_SGLANG_DIFF=(
  git -C "${SGLANG_ROOT}"
  -c core.abbrev=40
  -c diff.algorithm=myers
  -c diff.context=3
  -c diff.indentHeuristic=false
  -c diff.interHunkContext=0
  -c diff.mnemonicPrefix=false
  -c diff.noprefix=false
  -c diff.orderFile=/dev/null
  -c diff.relative=false
  -c diff.renames=false
  -c diff.suppressBlankEmpty=false
  --no-pager diff
  --no-ext-diff --no-textconv --no-color
  --full-index --src-prefix=a/ --dst-prefix=b/ --unified=3
  --inter-hunk-context=0 --no-renames --diff-algorithm=myers
  --no-indent-heuristic -O/dev/null
)
"${CANONICAL_SGLANG_DIFF[@]}" \
  --output="${SGLANG_OVERLAY_PATCH}" -- python/pyproject.toml
if [ "$("${CANONICAL_SGLANG_DIFF[@]}" --no-patch --numstat -- python/pyproject.toml)" != $'4\t4\tpython/pyproject.toml' ]; then
  echo "ERROR: SGLang cu129 overlay has an unexpected diff size." >&2
  exit 2
fi
if [ "$(sha256sum "${SGLANG_ROOT}/python/pyproject.toml" | awk '{print $1}')" != "${EXPECTED_SGLANG_OVERLAY_PYPROJECT_SHA256}" ]; then
  echo "ERROR: SGLang cu129 overlay content does not match the reviewed policy." >&2
  exit 2
fi

if [[ -e "$ENV_PREFIX" || -L "$prefix_path" ]]; then
  echo "ERROR: environment prefix appeared during setup: $ENV_PREFIX" >&2
  exit 2
fi
echo "[bridge060-build] creating ${ENV_PREFIX}"
"${MAMBA_EXE}" create -y -p "${ENV_PREFIX}" --file "${LOCK_DIR}/conda-linux-64.lock"
UV_BIN="${ENV_PREFIX}/bin/uv"
if [ ! -x "${PYTHON_BIN}" ] || [ ! -x "${UV_BIN}" ]; then
  echo "ERROR: incomplete micromamba environment at ${ENV_PREFIX}." >&2
  exit 2
fi

record_owner

echo "[bridge060-build] environment=${ENV_PREFIX}"
echo "[bridge060-build] dependencies=${DEPS_ROOT}"

"${PYTHON_BIN}" "$(dirname "${TMS_TOOL}")/verify_environment.py" \
  --snapshot "${LOCK_DIR}" --scratch "${SCRATCH_BASE}" --conda-only
# Conda pip's direct_url.json names its build worker's unavailable directory.
# Reinstall the identical pip release so future strict freezes stay portable.
"${UV_BIN}" pip install --python "${PYTHON_BIN}" --no-deps --reinstall-package pip 'pip==26.2.1'
"${UV_BIN}" pip install --python "${PYTHON_BIN}" --constraint "${RESOLVED_MANIFEST}" \
  setuptools wheel pybind11 setuptools-rust setuptools-scm psutil

set_bridge_overlay() {
  local mode="$1"
  "${PYTHON_BIN}" - "${BRIDGE_ROOT}" "${mode}" <<'PY'
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
mode = sys.argv[2]
path = root / "pyproject.toml"
lock_path = root / "uv.lock"
base = subprocess.check_output(
    ["git", "-C", str(root), "show", "HEAD:pyproject.toml"], text=True
)
lock_base = subprocess.check_output(
    ["git", "-C", str(root), "show", "HEAD:uv.lock"], text=True
)
replacements = (
    (
        '    "megatron-core[dev,mlm]",\n',
        '    "megatron-core[mlm]",\n',
    ),
)
legacy_removed = (
    '    "nvidia-resiliency-ext",\n',
    '    "open-clip-torch>=3.2.0",\n',
    '    "flashinfer-python==0.6.8.post1",  # keep flashinfer-python and flashinfer-cubin in lockstep:\n',
    '    "flashinfer-cubin==0.6.8.post1",   # the runtime version-match check fails otherwise\n',
)
removed = legacy_removed + ('    "qwen-vl-utils",\n',)
legacy_overlay = base
for old, new in replacements:
    if legacy_overlay.count(old) != 1:
        raise SystemExit(f"expected exactly one Bridge dependency line: {old.rstrip()}")
    legacy_overlay = legacy_overlay.replace(old, new, 1)
for line in legacy_removed:
    if legacy_overlay.count(line) != 1:
        raise SystemExit(f"expected exactly one Bridge dependency line: {line.rstrip()}")
    legacy_overlay = legacy_overlay.replace(line, "", 1)
overlay = legacy_overlay
for line in removed[len(legacy_removed):]:
    if overlay.count(line) != 1:
        raise SystemExit(f"expected exactly one Bridge dependency line: {line.rstrip()}")
    overlay = overlay.replace(line, "", 1)

package_start = lock_base.index('[[package]]\nname = "megatron-bridge"\n')
package_end = lock_base.index("\n[[package]]\n", package_start + 1)
lock_section = lock_base[package_start:package_end]
lock_replacements = (
    (
        '    { name = "megatron-core", extra = ["dev", "mlm"] },\n',
        '    { name = "megatron-core", extra = ["mlm"] },\n',
    ),
    (
        '    { name = "megatron-core", extras = ["dev", "mlm"], editable = "3rdparty/Megatron-LM" },\n',
        '    { name = "megatron-core", extras = ["mlm"], editable = "3rdparty/Megatron-LM" },\n',
    ),
)
legacy_lock_removed = {
    '    { name = "nvidia-resiliency-ext" },\n': 2,
    '    { name = "open-clip-torch" },\n': 1,
    '    { name = "open-clip-torch", specifier = ">=3.2.0" },\n': 1,
    '    { name = "flashinfer-python" },\n': 1,
    '    { name = "flashinfer-python", specifier = "==0.6.8.post1" },\n': 1,
    '    { name = "flashinfer-cubin" },\n': 1,
    '    { name = "flashinfer-cubin", specifier = "==0.6.8.post1" },\n': 1,
}
lock_removed = {
    **legacy_lock_removed,
    '    { name = "qwen-vl-utils" },\n': 2,
}
for old, new in lock_replacements:
    if lock_section.count(old) != 1:
        raise SystemExit(f"expected exactly one Bridge lock dependency line: {old.rstrip()}")
    lock_section = lock_section.replace(old, new, 1)
legacy_lock_section = lock_section
for line, expected_count in legacy_lock_removed.items():
    if legacy_lock_section.count(line) != expected_count:
        raise SystemExit(
            "unexpected Bridge lock dependency count: "
            f"line={line.rstrip()!r} expected={expected_count} "
            f"observed={legacy_lock_section.count(line)}"
        )
    legacy_lock_section = legacy_lock_section.replace(line, "")
legacy_lock_overlay = lock_base[:package_start] + legacy_lock_section + lock_base[package_end:]
lock_section = legacy_lock_section
for line, expected_count in lock_removed.items():
    if line in legacy_lock_removed:
        continue
    if lock_section.count(line) != expected_count:
        raise SystemExit(
            "unexpected Bridge lock dependency count: "
            f"line={line.rstrip()!r} expected={expected_count} "
            f"observed={lock_section.count(line)}"
        )
    lock_section = lock_section.replace(line, "")
lock_overlay = lock_base[:package_start] + lock_section + lock_base[package_end:]

current = path.read_text()
lock_current = lock_path.read_text()
if current not in (base, legacy_overlay, overlay):
    raise SystemExit("Bridge pyproject.toml has changes beyond the approved text-runtime overlay")
if lock_current not in (lock_base, legacy_lock_overlay, lock_overlay):
    raise SystemExit("Bridge uv.lock has changes beyond the approved text-runtime overlay")
if mode == "restore":
    path.write_text(base)
    lock_path.write_text(lock_base)
elif mode == "apply":
    path.write_text(overlay)
    lock_path.write_text(lock_overlay)
else:
    raise SystemExit(f"unknown Bridge overlay mode: {mode}")
PY
}

# A prior successful/partial build leaves the approved overlay in the checkout.
# Restore both committed inputs, validate that no other tracked changes exist,
# then apply the metadata and root-lock edge changes as one atomic policy.
set_bridge_overlay restore
BRIDGE_STATUS="$(git -C "${BRIDGE_ROOT}" status --porcelain)"
if [ -n "${BRIDGE_STATUS}" ]; then
  echo "ERROR: unexpected tracked changes in the Bridge checkout before lock export:" >&2
  printf '%s\n' "${BRIDGE_STATUS}" >&2
  exit 2
fi

# The official lock already contains every pinned package needed by this
# revision. The approved lock overlay changes only the root dependency edge
# from MCore [dev,mlm] to [mlm] and deletes the same four Bridge dependencies as
# pyproject.toml. uv can therefore validate/export the text graph without a new,
# time-dependent resolution.
set_bridge_overlay apply

STATUS="$(git -C "${BRIDGE_ROOT}" status --porcelain)"
if [ "${STATUS}" != $' M pyproject.toml\n M uv.lock' ]; then
  echo "ERROR: unexpected tracked changes in the Bridge checkout:" >&2
  printf '%s\n' "${STATUS}" >&2
  exit 2
fi
CANONICAL_BRIDGE_DIFF=(
  git -C "${BRIDGE_ROOT}"
  -c core.abbrev=40
  -c diff.algorithm=myers
  -c diff.context=3
  -c diff.indentHeuristic=false
  -c diff.interHunkContext=0
  -c diff.mnemonicPrefix=false
  -c diff.noprefix=false
  -c diff.orderFile=/dev/null
  -c diff.relative=false
  -c diff.renames=false
  -c diff.suppressBlankEmpty=false
  --no-pager diff
  --no-ext-diff --no-textconv --no-color
  --full-index --src-prefix=a/ --dst-prefix=b/ --unified=3
  --inter-hunk-context=0 --no-renames --diff-algorithm=myers
  --no-indent-heuristic -O/dev/null
)
"${CANONICAL_BRIDGE_DIFF[@]}" \
  --output="${OVERLAY_PATCH}" -- pyproject.toml uv.lock
if [ "$("${CANONICAL_BRIDGE_DIFF[@]}" --no-patch --numstat -- pyproject.toml uv.lock)" != $'1\t6\tpyproject.toml\n2\t12\tuv.lock' ]; then
  echo "ERROR: Bridge text-runtime overlay has an unexpected diff size." >&2
  exit 2
fi
if [ "$(sha256sum "${BRIDGE_ROOT}/pyproject.toml" | awk '{print $1}')" != "${EXPECTED_OVERLAY_PYPROJECT_SHA256}" ]; then
  echo "ERROR: Bridge pyproject.toml overlay content does not match the reviewed policy." >&2
  exit 2
fi
if [ "$(sha256sum "${BRIDGE_ROOT}/uv.lock" | awk '{print $1}')" != "${EXPECTED_OVERLAY_UV_LOCK_SHA256}" ]; then
  echo "ERROR: Bridge uv.lock overlay content does not match the reviewed policy." >&2
  exit 2
fi

echo "[bridge060-build] exporting approved Bridge text-runtime lock"
(
  cd "${BRIDGE_ROOT}"
  "${UV_BIN}" export \
    --locked \
    --no-dev \
    --extra te \
    --no-emit-local \
    --no-emit-project \
    --prune flashinfer-python \
    --prune flashinfer-cubin \
    --prune open-clip-torch \
    --prune nvidia-resiliency-ext \
    --prune qwen-vl-utils \
    --prune av \
    --prune anyio \
    --prune openai \
    --prune timm \
    --output-file "${LOCK_EXPORT}"
)

"${PYTHON_BIN}" - "${LOCK_EXPORT}" <<'PY'
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pathlib import Path
import sys

forbidden = {
    canonicalize_name(name)
    for name in (
        "emerging-optimizers",
        "flashinfer-cubin",
        "flashinfer-python",
        "hypercorn",
        "megatron-energon",
        "multi-storage-client",
        "nvidia-cudnn-frontend",
        "nvidia-modelopt",
        "nvidia-resiliency-ext",
        "open-clip-torch",
        "openai",
        "orjson",
        "qwen-vl-utils",
        "av",
        "anyio",
        "quart",
        "tensorstore",
        "timm",
        "wget",
        "zstandard",
    )
}
observed = set()
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line or line.startswith("#") or line[0].isspace():
        continue
    observed.add(canonicalize_name(Requirement(line.removesuffix(" \\")).name))
unexpected = sorted(observed & forbidden)
if unexpected:
    raise SystemExit(f"forbidden distributions remain in Bridge runtime lock: {unexpected}")
PY

CU129_INDEX_ARGS=(
  --index "${PYTORCH_CU129_INDEX}"
  --index "${SGLANG_CU129_INDEX}"
  --index "${NVIDIA_INDEX}"
  --index-strategy unsafe-best-match
)

validate_cu129_bootstrap() {
  "${PYTHON_BIN}" - <<'PY'
import importlib.metadata
import torch

expected = {
    "torch": "2.13.0+cu129",
    "torchvision": "0.28.0+cu129",
    "torchaudio": "2.11.0+cu129",
    "torchcodec": "0.15.0+cu129",
    "cuda-python": "12.9.7",
    "nvidia-nccl-cu12": "2.29.7",
    "nvidia-cudnn-cu12": "9.20.0.48",
    "sgl-deep-ep": "0.1.1+cu129",
    "sgl-deep-gemm": "0.1.5.post3+cu129",
    "sglang-kernel": "0.4.6.post1+cu129",
}
observed = {name: importlib.metadata.version(name) for name in expected}
if observed != expected:
    raise SystemExit(f"cu129 bootstrap mismatch: expected={expected} observed={observed}")
if torch.__version__ != "2.13.0+cu129":
    raise SystemExit(f"expected bootstrap torch 2.13.0+cu129, got {torch.__version__}")
if torch.version.cuda != "12.9":
    raise SystemExit(f"expected bootstrap CUDA 12.9 torch, got {torch.version.cuda}")
PY
}

resolve_nccl_wheel_include() {
  "${PYTHON_BIN}" - <<'PY'
from importlib.metadata import distribution, version
from pathlib import Path
import re
import sys

distribution_name = "nvidia-nccl-cu12"
expected_version = "2.29.7"
observed_version = version(distribution_name)
if observed_version != expected_version:
    raise SystemExit(
        f"expected {distribution_name}=={expected_version}, got {observed_version}"
    )
root = Path(distribution(distribution_name).locate_file("nvidia/nccl")).resolve()
env_prefix = Path(sys.prefix).resolve()
if not root.is_relative_to(env_prefix):
    raise SystemExit(f"NCCL wheel resolved outside the target environment: {root}")
include_dir = root / "include"
header = include_dir / "nccl.h"
library = root / "lib" / "libnccl.so.2"
if not header.is_file():
    raise SystemExit(f"NCCL wheel header is missing: {header}")
if not library.is_file():
    raise SystemExit(f"NCCL wheel library is missing: {library}")
header_text = header.read_text()
observed_macro_values = []
for name in ("NCCL_MAJOR", "NCCL_MINOR", "NCCL_PATCH"):
    match = re.search(rf"^#define {name}[ \t]+([0-9]+)$", header_text, re.MULTILINE)
    if match is None:
        raise SystemExit(f"NCCL header is missing version macro {name}: {header}")
    observed_macro_values.append(int(match.group(1)))
observed_macros = tuple(observed_macro_values)
if observed_macros != (2, 29, 7):
    raise SystemExit(f"unexpected NCCL header version macros: {observed_macros}")
print(include_dir)
PY
}

CUDNN_WHEEL_INCLUDE_DIR=""
NCCL_WHEEL_INCLUDE_DIR=""

resolve_cudnn_wheel_include() {
  "${PYTHON_BIN}" - <<'PY'
from importlib.metadata import distribution, version
from packaging.version import Version
from pathlib import Path
import re
import sys

distribution_name = "nvidia-cudnn-cu12"
expected_version = "9.20.0.48"
observed_version = version(distribution_name)
if observed_version != expected_version:
    raise SystemExit(
        f"expected {distribution_name}=={expected_version}, got {observed_version}"
    )
root = Path(distribution(distribution_name).locate_file("nvidia/cudnn")).resolve()
env_prefix = Path(sys.prefix).resolve()
if not root.is_relative_to(env_prefix):
    raise SystemExit(f"cuDNN wheel resolved outside the target environment: {root}")
include_dir = root / "include"
header = include_dir / "cudnn.h"
version_header = include_dir / "cudnn_version.h"
library = root / "lib" / "libcudnn.so.9"
for required in (header, version_header, library):
    if not required.is_file():
        raise SystemExit(f"cuDNN wheel file is missing: {required}")
version_text = version_header.read_text()
header_version = []
for name in ("CUDNN_MAJOR", "CUDNN_MINOR", "CUDNN_PATCHLEVEL"):
    match = re.search(
        rf"^[ \t]*#[ \t]*define[ \t]+{name}[ \t]+([0-9]+)\b",
        version_text,
        re.MULTILINE,
    )
    if match is None:
        raise SystemExit(f"cuDNN header is missing version macro {name}: {version_header}")
    header_version.append(int(match.group(1)))
distribution_release = list(Version(observed_version).release)
if distribution_release[:3] != header_version:
    raise SystemExit(
        "cuDNN wheel/header version mismatch: "
        f"distribution={observed_version} header={header_version}"
    )
print(include_dir)
PY
}

validate_te_build_headers() {
  local build_cpath="$1"
  local cpp_bin
  cpp_bin="$(command -v c++ || true)"
  if [ -z "${cpp_bin}" ]; then
    echo "ERROR: a host C++ preprocessor is required for Transformer Engine." >&2
    return 2
  fi
  printf '%s\n' \
    '#include <cublas_v2.h>' \
    '#include <cublasLt.h>' \
    '#include <cuda.h>' \
    '#include <cuda_bf16.h>' \
    '#include <cuda_runtime.h>' \
    '#include <cuda_runtime_api.h>' \
    '#include <nvrtc.h>' \
    '#include <cudnn.h>' \
    '#include <nccl.h>' | \
    CPATH="${build_cpath}" "${cpp_bin}" -E -x c++ - >/dev/null
}

# uv builds source distributions before installing the rest of a sync
# transaction. Bootstrap Torch and the native-extension toolchain first so
# all source builds see the locked headers and wheels.
echo "[bridge060-build] bootstrapping native-extension build requirements"
"${UV_BIN}" pip install \
  --python "${PYTHON_BIN}" \
  --prerelease=allow \
  --constraint "${RESOLVED_MANIFEST}" \
  "${CU129_INDEX_ARGS[@]}" \
  "torch==2.13.0+cu129" \
  "torchvision==0.28.0+cu129" \
  "torchaudio==2.11.0+cu129" \
  "torchcodec==0.15.0+cu129" \
  "cuda-python==12.9.7" \
  "nvidia-nccl-cu12==2.29.7" \
  "nvidia-cudnn-cu12==9.20.0.48" \
  "sgl-deep-ep==0.1.1+cu129" \
  "sgl-deep-gemm==0.1.5.post3+cu129" \
  "sglang-kernel==0.4.6.post1+cu129" \
  numpy packaging psutil ninja pybind11 cython \
  setuptools wheel setuptools-rust setuptools-scm
validate_cu129_bootstrap
NCCL_WHEEL_INCLUDE_DIR="$(resolve_nccl_wheel_include)"
CUDNN_WHEEL_INCLUDE_DIR="$(resolve_cudnn_wheel_include)"
TE_BUILD_CPATH="${NCCL_WHEEL_INCLUDE_DIR}:${CUDNN_WHEEL_INCLUDE_DIR}:${CUDA_TOOLKIT_INCLUDE_DIR}"
validate_te_build_headers "${TE_BUILD_CPATH}"

echo "[bridge060-build] restoring the checksummed resolved environment"
CPATH="${TE_BUILD_CPATH}" "${UV_BIN}" pip sync \
  --python "${PYTHON_BIN}" \
  --strict \
  "${CU129_INDEX_ARGS[@]}" \
  --no-build-isolation \
  "${RESOLVED_MANIFEST}"
"${PYTHON_BIN}" "$(dirname "${TMS_TOOL}")/install_sglang_locked.py" \
  --snapshot "${LOCK_DIR}" --scratch "${SCRATCH_BASE}"
RESOLUTION_MODE="reused_checksummed_manifest"

# Bridge 0.6.0 imports ModelOpt unconditionally inside save_hf_weights(), even
# for a plain BF16, non-quantized export. Keep MCore's broad dev extra excluded,
# but install the three exact wheels already pinned by the official Bridge lock.
# All remaining ModelOpt requirements are supplied by the exported text lock;
# the subsequent pip check fails closed if that upstream contract changes.
"${UV_BIN}" pip install \
  --python "${PYTHON_BIN}" \
  --no-deps \
  "nvidia-modelopt @ https://pypi.nvidia.com/nvidia-modelopt/nvidia_modelopt-0.46.0rc1-py3-none-any.whl#sha256=9eb5393812462674283d1919626d8ef23e17f15530b6626a6aaa32c5b810c5ad" \
  "nvidia-ml-py @ https://files.pythonhosted.org/packages/23/45/caa600acfab94560807a20a64b5830d2cd3c3202b7f1328644d70b7d6bd8/nvidia_ml_py-13.610.43-py3-none-any.whl#sha256=f13c72698edef492f985cc225f14faafe68ae065a2e407f45bdf6f4b9b43fde8" \
  "pulp @ https://files.pythonhosted.org/packages/dd/6e/d674f1dde91c71e2ac19e5e5cf1ee6d5845e3aefecd9c39ed9c4b0c9a696/pulp-3.3.2-py3-none-any.whl#sha256=631b166f72086971a9597f7a0233ababa99bb8d50a01cd543f7758be5a9f86c0"

"${UV_BIN}" pip install --python "${PYTHON_BIN}" --no-deps -e "${MCORE_ROOT}"
"${UV_BIN}" pip install --python "${PYTHON_BIN}" --no-deps -e "${BRIDGE_ROOT}"
"${UV_BIN}" pip check --python "${PYTHON_BIN}"

READY_MARKER_TMP="$(mktemp "${READY_MARKER}.tmp.XXXXXXXX")"
RESOLVED_MANIFEST_DIGEST="$(sha256sum "${RESOLVED_MANIFEST}" | awk '{print $1}')"

"${PYTHON_BIN}" - \
  "${READY_MARKER_TMP}" \
  "${ENV_NAME}" \
  "${ENV_PREFIX}" \
  "${DEPS_ROOT}" \
  "${BRIDGE_ROOT}" \
  "${SGLANG_ROOT}" \
  "${BRIDGE_COMMIT}" \
  "${MCORE_COMMIT}" \
  "${SGLANG_COMMIT}" \
  "${TE_COMMIT}" \
  "${RUNTIME_POLICY_SCHEMA}" \
  "${OVERLAY_PATCH}" \
  "${SGLANG_OVERLAY_PATCH}" \
  "${CU129_CONSTRAINTS}" \
  "${RESOLVED_MANIFEST}" \
  "${RESOLVED_MANIFEST_DIGEST}" \
  "${NCCL_WHEEL_INCLUDE_DIR}" \
  "${CUDNN_WHEEL_INCLUDE_DIR}" \
  "${CUDA_TOOLKIT_INCLUDE_DIR}" \
  "${RESOLUTION_MODE}" <<'PY'
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
from packaging.utils import canonicalize_name
from packaging.version import Version
from pathlib import Path
import re
import sys

import torch
import transformers
import transformer_engine.pytorch
import transformer_engine_torch
import megatron.core
import ray
import datasets
import sglang_router
import wandb
from megatron.bridge import AutoBridge
from megatron.bridge.peft.lora import LoRA
from modelopt.torch.quantization.utils import is_quantized
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM

(
    marker,
    env_name,
    env_prefix,
    deps_root,
    bridge_root,
    sglang_root,
    bridge_commit,
    mcore_commit,
    sglang_commit,
    te_commit,
    runtime_policy_schema,
    overlay_patch,
    sglang_overlay_patch,
    cu129_constraints,
    resolved_manifest,
    resolved_manifest_digest,
    nccl_wheel_include_dir,
    cudnn_wheel_include_dir,
    cuda_toolkit_include_dir,
    resolution_mode,
) = sys.argv[1:]

if sys.version_info[:2] != (3, 12):
    raise SystemExit(f"expected Python 3.12, got {sys.version}")
expected_cuda_runtime_versions = {
    "torch": "2.13.0+cu129",
    "torchvision": "0.28.0+cu129",
    "torchaudio": "2.11.0+cu129",
    "torchcodec": "0.15.0+cu129",
    "cuda_python": "12.9.7",
    "nvidia_nccl_cu12": "2.29.7",
    "nvidia_cudnn_cu12": "9.20.0.48",
    "sgl_deep_ep": "0.1.1+cu129",
    "sgl_deep_gemm": "0.1.5.post3+cu129",
    "sglang_kernel": "0.4.6.post1+cu129",
    "humming_kernels": "0.1.10",
    "nvidia_cutlass_dsl": "4.6.2",
}
cuda_runtime_distribution_names = {
    "torch": "torch",
    "torchvision": "torchvision",
    "torchaudio": "torchaudio",
    "torchcodec": "torchcodec",
    "cuda_python": "cuda-python",
    "nvidia_nccl_cu12": "nvidia-nccl-cu12",
    "nvidia_cudnn_cu12": "nvidia-cudnn-cu12",
    "sgl_deep_ep": "sgl-deep-ep",
    "sgl_deep_gemm": "sgl-deep-gemm",
    "sglang_kernel": "sglang-kernel",
    "humming_kernels": "humming-kernels",
    "nvidia_cutlass_dsl": "nvidia-cutlass-dsl",
}
cuda_runtime_versions = {
    key: importlib.metadata.version(distribution)
    for key, distribution in cuda_runtime_distribution_names.items()
}
if cuda_runtime_versions != expected_cuda_runtime_versions:
    raise SystemExit(
        "cu129 runtime mismatch: "
        f"expected={expected_cuda_runtime_versions} observed={cuda_runtime_versions}"
    )
if torch.__version__ != "2.13.0+cu129":
    raise SystemExit(f"expected torch 2.13.0+cu129, got {torch.__version__}")
if torch.version.cuda != "12.9":
    raise SystemExit(f"expected a CUDA 12.9 torch build, got {torch.version.cuda}")
nccl_root = Path(
    importlib.metadata.distribution("nvidia-nccl-cu12").locate_file("nvidia/nccl")
).resolve()
nccl_include_dir = nccl_root / "include"
nccl_header = nccl_include_dir / "nccl.h"
nccl_library = nccl_root / "lib" / "libnccl.so.2"
if nccl_include_dir != Path(nccl_wheel_include_dir).resolve():
    raise SystemExit(
        "NCCL build include path mismatch: "
        f"used={nccl_wheel_include_dir} resolved={nccl_include_dir}"
    )
if not nccl_root.is_relative_to(Path(env_prefix).resolve()):
    raise SystemExit(f"NCCL wheel resolved outside the target environment: {nccl_root}")
if not nccl_header.is_file() or not nccl_library.is_file():
    raise SystemExit(f"incomplete NCCL wheel at {nccl_root}")
nccl_header_text = nccl_header.read_text()
nccl_header_version_values = []
for name in ("NCCL_MAJOR", "NCCL_MINOR", "NCCL_PATCH"):
    match = re.search(
        rf"^#define {name}[ \t]+([0-9]+)$", nccl_header_text, re.MULTILINE
    )
    if match is None:
        raise SystemExit(f"NCCL header is missing version macro {name}: {nccl_header}")
    nccl_header_version_values.append(int(match.group(1)))
nccl_header_version = tuple(nccl_header_version_values)
if nccl_header_version != (2, 29, 7):
    raise SystemExit(f"unexpected NCCL header version macros: {nccl_header_version}")
cudnn_distribution_version = importlib.metadata.version("nvidia-cudnn-cu12")
if cudnn_distribution_version != "9.20.0.48":
    raise SystemExit(
        "expected nvidia-cudnn-cu12==9.20.0.48, got "
        + cudnn_distribution_version
    )
cudnn_root = Path(
    importlib.metadata.distribution("nvidia-cudnn-cu12").locate_file("nvidia/cudnn")
).resolve()
cudnn_include_dir = cudnn_root / "include"
cudnn_header = cudnn_include_dir / "cudnn.h"
cudnn_version_header = cudnn_include_dir / "cudnn_version.h"
cudnn_library = cudnn_root / "lib" / "libcudnn.so.9"
if cudnn_include_dir != Path(cudnn_wheel_include_dir).resolve():
    raise SystemExit(
        "cuDNN build include path mismatch: "
        f"used={cudnn_wheel_include_dir} resolved={cudnn_include_dir}"
    )
if not cudnn_root.is_relative_to(Path(env_prefix).resolve()):
    raise SystemExit(f"cuDNN wheel resolved outside the target environment: {cudnn_root}")
for required in (cudnn_header, cudnn_version_header, cudnn_library):
    if not required.is_file():
        raise SystemExit(f"cuDNN wheel file is missing: {required}")
cudnn_version_text = cudnn_version_header.read_text()
cudnn_header_version = []
for name in ("CUDNN_MAJOR", "CUDNN_MINOR", "CUDNN_PATCHLEVEL"):
    match = re.search(
        rf"^[ \t]*#[ \t]*define[ \t]+{name}[ \t]+([0-9]+)\b",
        cudnn_version_text,
        re.MULTILINE,
    )
    if match is None:
        raise SystemExit(
            f"cuDNN header is missing version macro {name}: {cudnn_version_header}"
        )
    cudnn_header_version.append(int(match.group(1)))
if list(Version(cudnn_distribution_version).release)[:3] != cudnn_header_version:
    raise SystemExit(
        "cuDNN wheel/header version mismatch: "
        f"distribution={cudnn_distribution_version} header={cudnn_header_version}"
    )
cuda_home = Path(os.environ["CUDA_HOME"]).resolve()
cuda_include_dir = Path(cuda_toolkit_include_dir).resolve()
if not cuda_include_dir.is_relative_to(cuda_home):
    raise SystemExit(
        f"CUDA toolkit include resolves outside CUDA_HOME: {cuda_include_dir}"
    )
cuda_runtime_header = cuda_include_dir / "cuda_runtime_api.h"
cuda_version_header = cuda_include_dir / "cuda.h"
if not cuda_runtime_header.is_file() or not cuda_version_header.is_file():
    raise SystemExit(f"incomplete CUDA toolkit headers at {cuda_include_dir}")
cuda_version_match = re.search(
    r"^[ \t]*#[ \t]*define[ \t]+CUDA_VERSION[ \t]+([0-9]+)\b",
    cuda_version_header.read_text(),
    re.MULTILINE,
)
if cuda_version_match is None:
    raise SystemExit(f"CUDA_VERSION is missing from {cuda_version_header}")
cuda_version = int(cuda_version_match.group(1))
if cuda_version != 12090:
    raise SystemExit(f"expected CUDA_VERSION 12090, got {cuda_version}")
if hasattr(transformer_engine_torch, "ep_initialize"):
    raise SystemExit("Transformer Engine was built with out-of-scope NCCL-EP bindings")
if transformers.__version__ != "5.12.1":
    raise SystemExit(f"expected transformers 5.12.1, got {transformers.__version__}")
bridge_version = importlib.metadata.version("megatron-bridge")
mcore_version = importlib.metadata.version("megatron-core")
if Version(bridge_version).base_version != "0.6.0":
    raise SystemExit(
        "expected Megatron Bridge base version 0.6.0, got " + bridge_version
    )
if Version(mcore_version).base_version != "0.19.0":
    raise SystemExit(
        "expected Megatron Core base version 0.19.0, got " + mcore_version
    )
if importlib.metadata.version("flashinfer-python") != "0.6.17":
    raise SystemExit(
        "expected SGLang-owned FlashInfer 0.6.17, got "
        + importlib.metadata.version("flashinfer-python")
    )
if importlib.metadata.version("transformer-engine") != "2.17.1+4329ff84":
    raise SystemExit(
        "expected Transformer Engine 2.17.1+4329ff84, got "
        + importlib.metadata.version("transformer-engine")
    )
if importlib.metadata.version("nvidia-modelopt") != "0.46.0rc1":
    raise SystemExit(
        "expected NVIDIA ModelOpt 0.46.0rc1, got "
        + importlib.metadata.version("nvidia-modelopt")
    )
if importlib.metadata.version("nvidia-ml-py") != "13.610.43":
    raise SystemExit(
        "expected nvidia-ml-py 13.610.43, got "
        + importlib.metadata.version("nvidia-ml-py")
    )
if importlib.metadata.version("pulp") != "3.3.2":
    raise SystemExit(
        "expected PuLP 3.3.2, got " + importlib.metadata.version("pulp")
    )
if importlib.metadata.version("anyio") != "4.14.2":
    raise SystemExit(
        "expected AnyIO 4.14.2, got " + importlib.metadata.version("anyio")
    )
ray_version = importlib.metadata.version("ray")
if ray_version != "2.55.1":
    raise SystemExit(f"expected Ray 2.55.1, got {ray_version}")
sglang_router_version = importlib.metadata.version("sglang-router")
if sglang_router_version != "0.3.2":
    raise SystemExit(f"expected SGLang Router 0.3.2, got {sglang_router_version}")
excluded_runtime_distributions = [
    "av",
    "emerging-optimizers",
    "hypercorn",
    "megatron-energon",
    "multi-storage-client",
    "nvidia-resiliency-ext",
    "open-clip-torch",
    "qwen-vl-utils",
    "quart",
    "tensorstore",
    "wget",
]
for excluded_distribution in excluded_runtime_distributions:
    try:
        excluded_version = importlib.metadata.version(excluded_distribution)
    except importlib.metadata.PackageNotFoundError:
        continue
    raise SystemExit(
        f"excluded phase-1 distribution remains installed: "
        f"{excluded_distribution}=={excluded_version}"
    )
try:
    cubin_version = importlib.metadata.version("flashinfer-cubin")
except importlib.metadata.PackageNotFoundError:
    cubin_version = None
if cubin_version == "0.6.8.post1":
    raise SystemExit("stale Bridge FlashInfer cubin 0.6.8.post1 remains installed")
cu13_distributions = sorted(
    f"{distribution.metadata.get('Name')}=={distribution.version}"
    for distribution in importlib.metadata.distributions()
    if canonicalize_name(distribution.metadata.get("Name", "")).endswith("-cu13")
)
if cu13_distributions:
    raise SystemExit(f"CUDA 13 distributions remain installed: {cu13_distributions}")

bridge_origin = Path(inspect.getfile(AutoBridge)).resolve()
mcore_origin = Path(inspect.getfile(megatron.core)).resolve()
sglang_origin = Path(inspect.getfile(Qwen3_5ForCausalLM)).resolve()
ray_origin = Path(inspect.getfile(ray)).resolve()
datasets_origin = Path(inspect.getfile(datasets)).resolve()
sglang_router_origin = Path(inspect.getfile(sglang_router)).resolve()
wandb_origin = Path(inspect.getfile(wandb)).resolve()
ray_executable = (Path(env_prefix) / "bin" / "ray").resolve()
if not ray_executable.is_file() or not os.access(ray_executable, os.X_OK):
    raise SystemExit(
        f"Ray CLI is missing or not executable in the target environment: {ray_executable}"
    )
if not bridge_origin.is_relative_to(Path(bridge_root).resolve()):
    raise SystemExit(f"Megatron Bridge imported from unexpected path: {bridge_origin}")
if not mcore_origin.is_relative_to(Path(bridge_root).resolve() / "3rdparty" / "Megatron-LM"):
    raise SystemExit(f"Megatron Core imported from unexpected path: {mcore_origin}")
if not sglang_origin.is_relative_to(Path(sglang_root).resolve()):
    raise SystemExit(f"SGLang Qwen3.5 imported from unexpected path: {sglang_origin}")
if not ray_origin.is_relative_to(Path(env_prefix).resolve()):
    raise SystemExit(f"Ray imported from outside the target environment: {ray_origin}")
for runtime_name, runtime_origin in (
    ("datasets", datasets_origin),
    ("SGLang Router", sglang_router_origin),
    ("Weights & Biases", wandb_origin),
):
    if not runtime_origin.is_relative_to(Path(env_prefix).resolve()):
        raise SystemExit(
            f"{runtime_name} imported from outside the target environment: {runtime_origin}"
        )

# Keep imports live so the marker proves both key public APIs resolved.
assert (
    AutoBridge is not None
    and LoRA is not None
    and Qwen3_5ForCausalLM is not None
    and is_quantized is not None
)

overlay_patch_sha256 = hashlib.sha256(Path(overlay_patch).read_bytes()).hexdigest()
sglang_overlay_patch_sha256 = hashlib.sha256(
    Path(sglang_overlay_patch).read_bytes()
).hexdigest()
cu129_constraints_sha256 = hashlib.sha256(Path(cu129_constraints).read_bytes()).hexdigest()

payload = {
    "schema": "bridge060_preflight_environment_v10",
    "status": "ready_for_bridge060_preflight",
    "scope": "phase1_bridge_lora_preflight_only",
    "environment_name": env_name,
    "environment_prefix": env_prefix,
    "dependencies_root": deps_root,
    "bridge_root": bridge_root,
    "sglang_root": sglang_root,
    "commits": {
        "megatron_bridge": bridge_commit,
        "megatron_core": mcore_commit,
        "sglang": sglang_commit,
        "transformer_engine": te_commit,
    },
    "versions": {
        "python": ".".join(map(str, sys.version_info[:3])),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torchvision": cuda_runtime_versions["torchvision"],
        "torchaudio": cuda_runtime_versions["torchaudio"],
        "torchcodec": cuda_runtime_versions["torchcodec"],
        "cuda_python": cuda_runtime_versions["cuda_python"],
        "nvidia_nccl_cu12": cuda_runtime_versions["nvidia_nccl_cu12"],
        "nvidia_cudnn_cu12": cudnn_distribution_version,
        "sgl_deep_ep": cuda_runtime_versions["sgl_deep_ep"],
        "sgl_deep_gemm": cuda_runtime_versions["sgl_deep_gemm"],
        "sglang_kernel": cuda_runtime_versions["sglang_kernel"],
        "humming_kernels": cuda_runtime_versions["humming_kernels"],
        "nvidia_cutlass_dsl": cuda_runtime_versions["nvidia_cutlass_dsl"],
        "transformers": transformers.__version__,
        "megatron_bridge": bridge_version,
        "megatron_core": mcore_version,
        "sglang": importlib.metadata.version("sglang"),
        "flashinfer_python": importlib.metadata.version("flashinfer-python"),
        "flashinfer_cubin": cubin_version,
        "transformer_engine": importlib.metadata.version("transformer-engine"),
        "nvidia_modelopt": importlib.metadata.version("nvidia-modelopt"),
        "nvidia_ml_py": importlib.metadata.version("nvidia-ml-py"),
        "pulp": importlib.metadata.version("pulp"),
        "anyio": importlib.metadata.version("anyio"),
        "ray": ray_version,
        "sglang_router": sglang_router_version,
        "datasets": importlib.metadata.version("datasets"),
        "wandb": importlib.metadata.version("wandb"),
    },
    "cuda_contract": {
        "toolkit_release": "12.9",
        "wheel_tag": "cu129",
        "pytorch_index": "https://download.pytorch.org/whl/cu129",
        "sglang_index": "https://docs.sglang.ai/whl/cu129/",
        "constraints": cu129_constraints,
        "constraints_sha256": cu129_constraints_sha256,
        "forbidden_distribution_suffix": "-cu13",
        "observed_forbidden_distributions": cu13_distributions,
    },
    "transformer_engine_build": {
        "nvte_framework": "pytorch",
        "nvte_with_nccl_ep": "0",
        "pytorch_ep_binding_present": False,
        "build_cpath_order": [
            "nvidia_nccl_cu12",
            "nvidia_cudnn_cu12",
            "cuda_toolkit",
        ],
        "inherits_ambient_cpath": False,
        "host_cpp_preprocess_probe": "passed",
        "scope": "dense_qwen_ep1",
    },
    "nccl_header_contract": {
        "distribution": "nvidia-nccl-cu12",
        "version": cuda_runtime_versions["nvidia_nccl_cu12"],
        "include_dir": str(nccl_include_dir),
        "header": str(nccl_header),
        "header_sha256": hashlib.sha256(nccl_header.read_bytes()).hexdigest(),
        "header_version": list(nccl_header_version),
        "library": str(nccl_library),
        "injection": "command_scoped_cpath",
        "runtime_loader_override": False,
    },
    "cudnn_header_contract": {
        "distribution": "nvidia-cudnn-cu12",
        "version": cudnn_distribution_version,
        "include_dir": str(cudnn_include_dir),
        "header": str(cudnn_header),
        "header_sha256": hashlib.sha256(cudnn_header.read_bytes()).hexdigest(),
        "version_header": str(cudnn_version_header),
        "version_header_sha256": hashlib.sha256(
            cudnn_version_header.read_bytes()
        ).hexdigest(),
        "header_version": cudnn_header_version,
        "library": str(cudnn_library),
        "injection": "command_scoped_cpath",
        "runtime_loader_override": False,
    },
    "cuda_header_contract": {
        "cuda_home": str(cuda_home),
        "include_dir": str(cuda_include_dir),
        "runtime_header": str(cuda_runtime_header),
        "runtime_header_sha256": hashlib.sha256(
            cuda_runtime_header.read_bytes()
        ).hexdigest(),
        "version_header": str(cuda_version_header),
        "version_header_sha256": hashlib.sha256(
            cuda_version_header.read_bytes()
        ).hexdigest(),
        "cuda_version": cuda_version,
        "toolkit_release": "12.9",
        "include_policy": "targets_arch_linux_then_root",
        "injection": "command_scoped_cpath",
        "runtime_loader_override": False,
    },
    "module_origins": {
        "megatron_bridge": str(bridge_origin),
        "megatron_core": str(mcore_origin),
        "sglang_qwen35": str(sglang_origin),
        "ray": str(ray_origin),
        "datasets": str(datasets_origin),
        "sglang_router": str(sglang_router_origin),
        "wandb": str(wandb_origin),
    },
    "executables": {
        "ray": str(ray_executable),
    },
    "approved_overlay": {
        "runtime_policy_schema": runtime_policy_schema,
        "reason": (
            "phase-1 text runtime: MCore dev is absent; SGLang owns "
            "FlashInfer/timm; ModelOpt is retained for Bridge HF export; "
            "OpenCLIP and NVRx capabilities are out of scope"
        ),
        "patch": overlay_patch,
        "patch_sha256": overlay_patch_sha256,
        "file_sha256": {
            "pyproject.toml": hashlib.sha256(
                (Path(bridge_root) / "pyproject.toml").read_bytes()
            ).hexdigest(),
            "uv.lock": hashlib.sha256(
                (Path(bridge_root) / "uv.lock").read_bytes()
            ).hexdigest(),
        },
        "deleted_bridge_dependencies": [
            "nvidia-resiliency-ext",
            "open-clip-torch>=3.2.0",
            "flashinfer-python==0.6.8.post1",
            "flashinfer-cubin==0.6.8.post1",
            "qwen-vl-utils",
        ],
        "replaced_bridge_dependencies": {
            "megatron-core[dev,mlm]": "megatron-core[mlm]",
        },
        "bridge_export_runtime_distributions": {
            "nvidia-modelopt": "0.46.0rc1",
            "nvidia-ml-py": "13.610.43",
            "pulp": "3.3.2",
        },
        "sglang_runtime_owned_distributions": {
            "anyio": "4.14.2",
        },
        "slime_online_runtime_distributions": {
            "ray": "2.55.1",
            "ray_extra": "default",
            "sglang-router": "0.3.2",
        },
        "lock_pruned_distributions": [
            "flashinfer-python",
            "flashinfer-cubin",
            "open-clip-torch",
            "nvidia-resiliency-ext",
            "qwen-vl-utils",
            "av",
            "anyio",
            "openai",
            "timm",
        ],
        "lock_forbidden_distributions": [
            "emerging-optimizers",
            "flashinfer-cubin",
            "flashinfer-python",
            "hypercorn",
            "megatron-energon",
            "multi-storage-client",
            "nvidia-cudnn-frontend",
            "nvidia-modelopt",
            "nvidia-resiliency-ext",
            "open-clip-torch",
            "openai",
            "orjson",
            "qwen-vl-utils",
            "av",
            "anyio",
            "quart",
            "tensorstore",
            "timm",
            "wget",
            "zstandard",
        ],
        "excluded_runtime_distributions": excluded_runtime_distributions,
    },
    "approved_sglang_overlay": {
        "runtime_policy_schema": runtime_policy_schema,
        "reason": (
            "exact SGLang commit with its reviewed CUDA 12.9/cu129 dependency "
            "branch; source code and package commits remain unchanged"
        ),
        "patch": sglang_overlay_patch,
        "patch_sha256": sglang_overlay_patch_sha256,
        "file_sha256": {
            "python/pyproject.toml": hashlib.sha256(
                (Path(sglang_root) / "python" / "pyproject.toml").read_bytes()
            ).hexdigest(),
        },
        "replaced_sglang_dependencies": {
            "cuda-python>=13.0": "cuda-python>=12,<13",
            "flashinfer_python[cu13]==0.6.17": "flashinfer_python[cu12]==0.6.17",
            "humming-kernels[cu13]==0.1.10": "humming-kernels[cu12]==0.1.10",
            "nvidia-cutlass-dsl[cu13]==4.6.2": "nvidia-cutlass-dsl==4.6.2",
        },
        "cu129_runtime_distributions": expected_cuda_runtime_versions,
    },
    "resolved_environment": {
        "manifest": resolved_manifest,
        "sha256": resolved_manifest_digest,
        "mode": resolution_mode,
    },
    "sglang_rust_extensions": "none",
}
path = Path(marker)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY

# Record native provenance before making this environment available to jobs.
"${PYTHON_BIN}" "${TMS_TOOL}" update --ready-marker "${READY_MARKER_TMP}"
"${PYTHON_BIN}" "${TMS_TOOL}" update --component apex --ready-marker "${READY_MARKER_TMP}"
verify_training_environment "$READY_MARKER_TMP"
SCRATCH_BASE="${SCRATCH_BASE}" PYTHON_BIN="${PYTHON_BIN}" \
  bash "$(dirname "${TMS_TOOL}")/../scripts/setup_cpu_scientific.sh"

mv "${READY_MARKER_TMP}" "${READY_MARKER}"
echo "[bridge060-build] ready_marker=${READY_MARKER}"
echo "[bridge060-build] complete"
