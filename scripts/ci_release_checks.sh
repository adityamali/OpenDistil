#!/usr/bin/env bash
# Fast CI gate: source tests, then both installable distributions in isolated envs.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
evidence=${1:?Pass an absolute evidence directory outside the source tree}
mkdir -p "$evidence"
evidence=$(cd "$evidence" && pwd)
on_exit() {
  status=$?
  trap - EXIT
  if [[ $status -ne 0 ]]; then
    python3 "$repo/scripts/ci_receipt.py" --evidence "$evidence" --kind fast \
      --status FAIL --exit-code "$status" || true
  fi
  exit "$status"
}
trap on_exit EXIT
wheelhouse=${OD_CI_WHEELHOUSE:-}

cd "$repo"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
if [[ -n ${OD_CI_CACHE_DIR:-} ]]; then
  export UV_CACHE_DIR="$OD_CI_CACHE_DIR"
else
  export UV_CACHE_DIR
  UV_CACHE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/opendistil-uv.XXXXXX")
fi

if [[ -n "$wheelhouse" ]]; then
  [[ -x .venv/bin/python ]] || { printf 'Offline source checks need an existing locked .venv\n' >&2; exit 1; }
  uv pip check --python .venv/bin/python
else
  uv sync --locked --extra image-cpu --extra service
fi
for suite in unit contracts qa; do
  marker=$suite
  if [[ "$suite" == contracts ]]; then
    marker=contract
  fi
  env PYTHONPATH="$repo/src" .venv/bin/python -m pytest -m "$marker" "tests/$suite" -q \
    > "$evidence/$suite.log" 2>&1
done

build_args=()
install_args=()
if [[ -n "$wheelhouse" ]]; then
  build_args=(--offline --no-index --find-links "$wheelhouse")
  install_args=(--offline --no-index --find-links "$wheelhouse")
fi
uv build ${build_args[@]+"${build_args[@]}"} --out-dir "$evidence/dist" > "$evidence/build.log" 2>&1
uv export --locked --no-dev --extra image-cpu --extra service --no-emit-project \
  -o "$evidence/locked-requirements.txt" > "$evidence/export.log" 2>&1
printf '%s\n' \
  'setuptools==84.2.1 --hash=sha256:ca140b45d5325a9478f880e351484f62fef15f336462e449ca0c03c873d589c2' \
  > "$evidence/build-constraints.txt"

for kind in wheel sdist; do
  if [[ "$kind" == wheel ]]; then
    packages=("$evidence"/dist/opendistil-*.whl)
  else
    packages=("$evidence"/dist/opendistil-*.tar.gz)
  fi
  [[ ${#packages[@]} == 1 && -f ${packages[0]} ]] || {
    printf 'Expected exactly one %s distribution\n' "$kind" >&2
    exit 1
  }
  package=${packages[0]}
  digest=$(.venv/bin/python -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$package")
  uri=$(.venv/bin/python -I -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).as_uri())' "$package")
  cp "$evidence/locked-requirements.txt" "$evidence/$kind-requirements.txt"
  printf '\nopendistil[image-cpu,service] @ %s --hash=sha256:%s\n' "$uri" "$digest" \
    >> "$evidence/$kind-requirements.txt"
  uv venv --python 3.12 "$evidence/$kind-env"
  uv --no-cache pip install ${install_args[@]+"${install_args[@]}"} --python "$evidence/$kind-env/bin/python" \
    --require-hashes --require-build-hashes \
    --build-constraints "$evidence/build-constraints.txt" \
    -r "$evidence/$kind-requirements.txt" > "$evidence/$kind-install.log" 2>&1
  uv pip check --python "$evidence/$kind-env/bin/python" >> "$evidence/$kind-install.log" 2>&1
  (
    cd "$evidence"
    env -u PYTHONPATH -u PYTHONHOME "$evidence/$kind-env/bin/python" \
      "$repo/tests/qa/test_release_regressions.py" > "$evidence/$kind-smoke.log" 2>&1
    env -u PYTHONPATH -u PYTHONHOME "$evidence/$kind-env/bin/opendistil" plugins \
      > "$evidence/$kind-plugins.json"
    env -u PYTHONPATH -u PYTHONHOME "$evidence/$kind-env/bin/opendistil" plan \
      --example optdigits-kd > "$evidence/$kind-plan.json"
  )
done

env -u PYTHONPATH -u PYTHONHOME .venv/bin/python -I "$repo/scripts/ci_receipt.py" \
  --evidence "$evidence" --kind fast
