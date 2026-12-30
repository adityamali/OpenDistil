# Alpha CI checks

The [public workflow](../.github/workflows/release-checks.yml) runs on pull requests, pushes to `main` or the `ci/release-checks` review branch, and manual dispatch. It uses GitHub's standard `macos-15` Apple silicon runner with read-only repository permissions. The job runs unit, contract and release regression checks, builds a wheel and source distribution, installs each in a fresh Python 3.12 environment with locked dependency hashes, and repeats the fixture smoke checks from each install.

The workflow uploads only a compact `receipt.json`. It binds the source commit and source-file digest, package hashes, test-log hashes, Python and uv versions, and the runner architecture. Test logs and package archives remain in the job workspace and are not uploaded. A failing check emits a `FAIL` receipt and a nonzero job exit.

Run the fast gate locally with:

```sh
bash scripts/ci_release_checks.sh "$(mktemp -d)/evidence"
```

The fast gate uses public packages and synthetic fixtures. It does not require model weights, protected evaluation data, or credentials. Use `OD_CI_WHEELHOUSE` with an already locked `.venv` for an offline local replay.

Real Optdigits, Qwen and device profiling require separate controlled jobs and independently reviewed receipts. Do not register a persistent runner holding private model inputs against the public repository or upload its run directory or raw logs. A physical target device check still needs an assigned SKU and qualification profile.

Source suites use the locked pytest development dependency and explicit `unit`, `contract` and `qa` markers. The clean installed smoke checks use Python's standard-library `unittest` runner, so pytest is not needed by package users. A passing local run does not substitute for a clean committed CI run and independent A5 audit.
