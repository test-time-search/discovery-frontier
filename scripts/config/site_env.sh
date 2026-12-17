# Source this file before reading setup or job paths. This performs no writes.
_discovery_site_exports="$(python3 -I "$(dirname "${BASH_SOURCE[0]}")/../../slime/utils/discovery_site.py")" || return 2
eval "${_discovery_site_exports}"
unset _discovery_site_exports

# Locate the manager after any site modules are loaded.
discovery_find_micromamba() {
  local candidate
  if [[ -n "${MAMBA_EXE:-}" ]]; then
    if [[ -f "$MAMBA_EXE" && -x "$MAMBA_EXE" ]]; then
      readlink -f "$MAMBA_EXE"
      return
    fi
  else
    for candidate in "$SCRATCH_BASE/bin/micromamba" "${HOME:-}/.local/bin/micromamba" "$(type -P micromamba || true)"; do
      if [[ -f "$candidate" && -x "$candidate" ]]; then
        readlink -f "$candidate"
        return
      fi
    done
  fi
  echo "ERROR: set MAMBA_EXE to an executable micromamba binary" >&2
  return 2
}
