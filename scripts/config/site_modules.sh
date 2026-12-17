# Source from a Slurm job before locating nvcc. Preloaded toolchains also work.
if [[ -n "${DISCOVERY_MODULE_INIT:-}" ]]; then
  if [[ ! -r "${DISCOVERY_MODULE_INIT}" ]]; then
    echo "ERROR: cannot read DISCOVERY_MODULE_INIT: ${DISCOVERY_MODULE_INIT}" >&2
    return 2
  fi
  _discovery_shell_flags=$-
  set +u
  if source "${DISCOVERY_MODULE_INIT}"; then
    _discovery_init_error=0
  else
    _discovery_init_error=1
  fi
  if [[ "$_discovery_shell_flags" == *u* ]]; then set -u; else set +u; fi
  unset _discovery_shell_flags
  if (( _discovery_init_error )); then
    unset _discovery_init_error
    echo "ERROR: module initialization failed: ${DISCOVERY_MODULE_INIT}" >&2
    return 2
  fi
  unset _discovery_init_error
fi
if [[ -n "${DISCOVERY_MODULES:-}" ]]; then
  if ! type module >/dev/null 2>&1; then
    echo "ERROR: configure DISCOVERY_MODULE_INIT or preload the requested modules" >&2
    return 2
  fi
  read -r -a _discovery_modules <<< "$DISCOVERY_MODULES"
  module load "${_discovery_modules[@]}" || return 2
  unset _discovery_modules
fi
