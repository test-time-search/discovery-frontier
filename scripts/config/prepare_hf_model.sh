#!/bin/bash
# Prepare a complete Hugging Face model under the shared artifact directory.
set -euo pipefail
repo_id="$1"
target="$2"
force="$3"
parent="$(dirname "$target")"
validator="$(dirname "${BASH_SOURCE[0]}")/validate_hf_model.py"
revision_args=()
if [[ "$repo_id" == Qwen/Qwen3-8B ]]; then
  revision="$(python3 "$validator" --revision)"
  revision_args=(--revision "$revision")
  echo "Model pin: $repo_id@$revision" >&2
fi

is_ready() {
  if [[ "$repo_id" == Qwen/Qwen3-8B ]]; then
    python3 "$validator" "$1"
  else
    [[ -s "$1/config.json" ]]
  fi
}

# Published caches can be pre-provisioned on a read-only filesystem. If a
# publisher has already created its lock, a reader only needs read access.
if [[ "$force" == 0 && ( -d "$target" || -r "$target.download.lock" ) ]]; then
  if (
    if [[ -r "$target.download.lock" ]]; then
      exec 8<"$target.download.lock" || exit 1
      flock -s 8 || exit 1
    fi
    [[ -d "$target" ]] && is_ready "$target"
  ); then
    echo "Using model at $target"
    exit 0
  fi
fi

mkdir -p "$parent"
exec 8>>"$target.download.lock"
flock 8
if [[ "$force" == 0 && -d "$target" ]] && is_ready "$target"; then
  echo "Using model at $target"
  exit 0
fi

staging="$(mktemp -d "$parent/.model-download.XXXXXXXX")"
cleanup() {
  if [[ -e "$staging/previous" && ! -e "$target" ]]; then
    mv -T -- "$staging/previous" "$target" || return
  fi
  rm -rf -- "$staging"
}
trap cleanup EXIT
hf download "$repo_id" "${revision_args[@]}" --local-dir "$staging/model"
is_ready "$staging/model"
if [[ -e "$target" ]]; then
  mv -T -- "$target" "$staging/previous"
fi
mv -T -- "$staging/model" "$target"
echo "Prepared model at $target"
