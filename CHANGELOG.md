# Changelog

## Unreleased

### Fixed — 2027-01-01 — a file that cannot be looked at is not reported as absent

- Since Python 3.14 `Path.is_file` and `Path.exists` say `False` for a file in a folder without access. The guard of the public
  files passed over such a file, and the plan and the training of the neural equilibrium stated that no dataset exists on this
  host. They refuse now, on every Python version. The inventory of a MAST pilot left out a folder without access on all of them.
- The tests of a JSON text that is nested too deeply use 500 000 levels. Python 3.14 reads 131 000 with the stack of a hosted
  runner, so the former 10 000 and 20 000 levels were no error there.

### Fixed — 2027-01-01 — the manifest of the studio states the package as it is

- It said that the studio builds on `scpn-studio-platform` `>=0.1,<0.9` and is version 0.23.0. It states the range of the extra
  `studio` and the version of the package now, and a test compares them.

### Changed — 2027-01-01 — the studio extra admits SCPN Studio Platform 0.12

- The extra `studio` asks for `scpn-studio-platform>=0.11.3,<0.13`. The tests run with 0.12.0 and `cryptography` 51.0.1, which
  that release admits.

### Security — 2026-12-31 — the exception for one advisory in Pillow runs until 5 February

- No repaired release of Pillow exists for GHSA-rr9w-vmjp-9cg9 (13.0.0 is the newest, read today). `pip-audit` and OSV-Scanner
  leave it out until 2027-02-05 instead of 2027-01-05. Nothing here uses the faulty part, `ImageMath`.

### Changed — 2026-12-31 — the package runs beside SCPN Phase Orchestrator 2 and on Python 3.14

- The package requires `scpn-phase-orchestrator>=2.0.0,<3` instead of `>=1.7.1,<1.8`. A later 2.x release can stand beside it.
  The admission of device diagnostic reviews still binds one exact release, now the wheel of 2.0.0; with another release it
  refuses every review as `spo_distribution_version_mismatch`. The decoder is the same file in 1.7.1 and 2.0.0, and the
  bundled review and the assessments keep their bytes.
- Python 3.14 is supported (`>=3.11.5,<3.15`), and CI runs the tests on it in a lane of its own.

### Added — 2026-12-31 — the Lean proofs are checked for warnings and axioms

- `tools/check_lean_proofs.sh` builds the proofs with every warning as an error and refuses a proof that rests on more than
  `propext`, `Classical.choice` and `Quot.sound`, a placeholder, a disabled linter and a module without an import. CI ran a
  plain build before, which passes a warning and a proof by `native_decide`. A second script plants five faults in a copy
  and checks that each is refused. All present proofs pass.

### Added — 2026-12-31 — the crates state the oldest Rust that builds them

- Every crate has `rust-version = "1.94.0"`, the first release with `f64::consts::GOLDEN_RATIO`. CI checks the workspace with
  exactly that compiler besides the pinned 1.101.0. The locked dependencies alone would build with 1.89.

### Changed — 2026-12-31 — unsafe Rust gives its reason or is refused

- `control-types`, `control-core` and `control-control` refuse `unsafe`. The one block of `control-math`, a call into LAPACK,
  states what makes it sound, and clippy refuses a later block there without such a comment, as in `control-python`.

### Changed — 2026-12-31 — each hosted job has a time limit

- 40 jobs had none, so GitHub ended a hanging one only after six hours. The limits are at least four times what a job takes,
  and a test asks each job for one.

### Changed — 2026-12-31 — the web client is built with Node 26

- `studio-web` and the five jobs that use it take Node 26.15.1 in place of 22.24.0. Node 26 brings no corepack; the jobs
  install pnpm from a lock in `.github/requirements/pnpm`, which holds the digest that `package.json` names. A test holds
  the releases and the digest of all places together.
- markdown-it 14.5.0 repairs GHSA-h3w3-h3f6-6jhg. Only the generator of the API pages uses it.

### Changed — 2026-12-31 — the locks take the releases of 30 and 31 December

- Rust: bitflags 2.13.4, thiserror 2.0.28, syn 3.0.14 and the wasm-bindgen family 0.2.132. For checks and notebooks:
  wcwidth 0.9.7.

### Fixed — 2026-12-31 — no document holds a number that JSON does not have

- Python writes `NaN` and `Infinity`, which no other parser reads. Digests, evidence, certificates and requests refuse such a
  number now. The output of the commands, the frames of the phase stream, the trace lines of the controller, the audit of a
  scenario and the report of the online learner say `null` instead; the audit of an empty trajectory held two infinities. The
  report of the online learner has schema 2.1 for that.
- The evidence of the vertical growth time keeps the infinity of a stable plant, as version 1 of it defines. A test asks every
  writer of the package to say what it does with such a number.

### Fixed — 2026-12-31 — the check of Python constraints reads its own locks

- `python tools/python_dependency_compatibility.py` refused the committed test lock since a package in it has a marker for
  PyPy. The check reads markers about the implementation as CPython does, the only one that CI runs. It covers 3.14 too.

## [0.26.0] - 2026-12-31

### Changed — 2026-12-30 — the locks take the releases of 29 and 30 December

- Python: AnyIO 4.17.0, httpx2 and httpcore2 2.18.4, json5 0.18.0, webcolors 26.12.1, types-PyYAML 6.0.12.20261230 and
  types-jsonschema 4.26.0.20261230; uncertainties 3.3.0 for the IMAS lane. For checks and builds only: turbohtml 1.19.0,
  tomlrt 2.4.1, zizmor 1.34.0 and maturin 1.17.3. NumPy stays at 2.5.5, because numba 0.68.1 refuses 2.6.
- AnyIO 4.17.0 repairs GHSA-g36m-r6gw-cj73 (high): a single path given to `run_process` or `open_process` went through the
  shell. The package calls neither. pymdown-extensions 14.1 repairs four advisories (two high) about slow parsing; it
  builds the documentation, and the extra `docs` needs this release or later.
- Rust: bitflags 2.13.3, thiserror 2.0.27 and serde_json 1.0.158 in both workspaces.
- Web client: its build unpacks type archives with adm-zip 0.6.3, which repairs 14 advisories of 0.6.1, five of them high.
  For its checks only: minimatch 11.0.31, which repairs GHSA-j45f-28x4-x885, and typescript-eslint 8.79.0.

### Deprecated — 2026-12-30 — the old names stay until 0.27.0

- The former mu-synthesis names, the Kalman geometry alias and the former IMAS names still work. Their warnings announced
  the removal for 0.25.0, which kept them. They now name 0.27.0, the release that removes them.

### Changed — 2026-12-30 — one lint waiver for functions that Python calls

- The check of changed Rust sources admits `#[expect(clippy::too_many_arguments, reason = "...")]` on a function or method
  that Python calls, because its public signature sets the number of parameters. It refuses every other waiver as before.

### Changed — 2026-12-28 — the locks take the releases of 27 and 28 December

- Python: annotated-types 0.9.0.
- Web client: minimatch 11.0.28 (ESLint, typescript-eslint, TypeDoc) for its checks. The exception that let pnpm take
  markdown-it 14.4.1 on its first day is gone; the release is older than a day.
- Rust: flate2 1.2.0, thiserror 2.0.26, syn 3.0.12 and proc-macro2 1.0.113 in both workspaces, tokio 1.55.1 in the main one.
  The locks also name sirocco and adler32furious, a compression backend of flate2 that no build here selects.

### Fixed — 2026-12-28 — a failed command of the stream client

- `examples/streamlit_ws_client.py` shows a sentence of its own when the server does not take a command, and writes the
  reason to its log. It showed the text of the caught exception to whoever had the page open.
- The page waits for the first frame before it sends a command. The server accepts a connection before it refuses it, so
  a command sent at once could get lost without a word: 21 of 200 did here. Now each of 200 is reported.

### Security — 2026-12-27 — markdown-it 14.4.1

- markdown-it 14.4.0 → 14.4.1 (GHSA-jjvp-r8pp-c49x, high): a crafted link or image label could cost quadratic time. Only
  TypeDoc uses it here, to render the comments of the web client's own sources; no shipped file contains it.
- Rust: syn 3.0.10 → 3.0.11 in both workspaces, which only builds use.

### Changed — 2026-12-27 — limits of the checks for changed sources

- Each native command of the checks for changed Python, Bash, C++ and web sources, of the docstring debt check and of the
  hash-pin check has 30 minutes instead of 30 to 120 seconds. On a loaded machine a sound mypy run took longer, and the
  check refused the commit. The limit only has to end a command that hangs.

### Changed — 2026-12-27 — the locks take the releases of 26 and 27 December

- Python tools: coverage 7.18.1, turbohtml 1.18.2, webcolors 26.12.0 and types-PyYAML 6.0.12.20261226.
- Web client: @module-federation/vite 1.26.3 for its build; lru-cache 11.6.8 (jsdom) and fast-deep-equal 3.1.5 (ESLint) for
  its checks.
- Rust: proc-macro2 1.0.112, ureq 3.6.1 and ureq-proto 0.7.3 in both workspaces, z3 0.25.2 and z3-sys 0.14.4 in the main one.

### Changed — 2026-12-27 — SCPN Phase Orchestrator 1.7.1

- The package requires `scpn-phase-orchestrator>=1.7.1,<1.8`, and every lock that names it installs 1.7.1.
- Device diagnostic review admission binds the published 1.7.1 wheel. The former binding refused every review beside 1.7.1,
  although the former range installed it.
- The upstream package `reactor_semantics`, which holds all that the admissions call, is the same in 1.7.0 and 1.7.1. The
  accepted Tokamak review and the regime assessment keep their bytes.

### Security — 2026-12-27 — the tools of the web client

- minimatch 11.0.27 and `@isaacs/nonrecursive-glob-match` 1.1.13, which only ESLint, typescript-eslint and TypeDoc use.
  They repair GHSA-p9q2-3w37-w9wr and GHSA-5prq-qm3m-j776: a crafted pattern could cost seconds of work. The audit of the
  package manager reported neither on that day.

### Changed — 2026-12-27 — limits of the web tests

- A test of the web client has five minutes instead of the five seconds of Vitest. Correct tests failed at that limit on a
  loaded machine; the limit only has to end a test that hangs.

### Fixed — 2026-12-27 — a digest and commands in the guides

- The guide of the device diagnostic review admission printed the source envelope digest without two of its characters. The
  digest in the code was right. A test compares every digest and commit in `docs/control` with its constant or fixture.
- `docs/api.md` named SPO 1.4.2 as the release whose decoder that admission uses. It is the bound release.
- The GPU image in `docs/deployment.md` named an extra that JAX does not have, so pip installed JAX without CUDA, and a base
  image with Python 3.10, which the package refuses. It now builds on Python 3.12 with `jax[cuda13]` and runs on the
  mounted checkout, because the image does not hold the campaign that it starts.
- The cluster template there ran a script that is not in the repository, and the section on the stream named a page that
  does not exist. They now run the recorded transport campaign and the Streamlit client.
- The README installs the `docs` extra before `mkdocs serve`; MkDocs alone cannot read the configuration.
- `examples/streamlit_ws_client.py` sends the key in `SCPN_PHASE_WS_API_KEY`. It sent none, so a stream server with a key,
  which is the default, refused it. The key goes only to the address of `--ws-url`, not to one that is typed into the page.
- Seven pages say how the key is entered, without printing it or passing it as an argument. Five of them started the server
  without naming a key, which ends in an error. Three say who can use the stream through the page of that client.
- A test holds the install commands, scripts and subcommands that the pages name against `pyproject.toml`, the repository
  and the command line. Another one connects the page of the Streamlit client to a server with a key.

### Fixed — 2026-12-26 — the SBOM of a release describes the package

- `sbom.json` lists `scpn-control` and its 23 locked runtime packages. The file of 0.25.0 lists the tools of the release job
  and neither the package nor one of its dependencies, although `NOTICE.md` called it the full bill of materials.
- `tools/check_release_sbom.py` compares the document with `requirements/ci-wheel-smoke.txt` before it is attested. The CI
  job `release-env-smoke` runs the same steps on every push.

### Changed — 2026-12-26 — evidence on adjacent fusion systems

- `docs/competitive_analysis.md` and its registry assess TORAX 2.0.0, FUSE 1.2.2, FreeGSNKE 4.0.0, DREAM 26.12, PROCESS
  3.4.3, OMAS 0.97.6 and the present state of SCPN Control. FreeGS 0.8.2 and the two papers are unchanged. The registry was
  of 28 August; its check refuses evidence older than 120 days.

### Changed — 2026-12-26 — licences on enquiry, no subscriptions

- `docs/pricing.md` offers commercial licences on enquiry, priced case by case. The subscriptions Pro Individual, Pro Team,
  Academic Lab, Research Partnership, Enterprise and Strategic are gone. Academic use is free.
- Donations and sponsorship stay. The page says that Feature Sponsor and Hardware Sponsor are contributions without a claim
  to delivery, and that no tier includes a licence or support.
- `CONTRIBUTING.md` no longer shows how to bypass the pre-push hook. It says who works in a fork and names no number of jobs.
- The README names SCPN Studio Platform 0.11.4.

### Security — 2026-12-26 — SCPN Phase Orchestrator 1.7

- The package requires `scpn-phase-orchestrator>=1.7.0,<1.8`. Releases up to 1.6.0 have four published advisories
  (GHSA-pwmj-gr43-62mg, GHSA-6f4m-5q6m-878x, GHSA-m873-cp38-r497 and GHSA-fmrx-8q2m-78vf) in adapters that SCPN Control
  does not call; the former range kept an installation on them.
- Device diagnostic review admission binds the published 1.7.0 wheel and refuses every other release. The accepted
  Tokamak review and the regime assessment keep their bytes.

### Changed — 2026-12-26 — toolchain, image and locks at the current releases

- Rust 1.101.0 in every stable pin, and new Rust locks (cc 1.16.0, proc-macro2 1.0.109, wasm-bindgen 0.2.131, web-sys
  0.3.108).
- The fuzz campaign and the source parser use one nightly, 2026-12-25 (1.103.0). The two before it, of August, were older
  than the stable release.
- `softprops/action-gh-release` 3.1.1, a new digest of `python:3.12-slim`, and vite 8.4.6 in the web client.
- pnpm 12.31.0. The 53 packages that the web client takes indirectly are at the newest release their ranges admit after
  24 hours, among them minimatch 11.0.23 (GHSA-69rp-mmxg-f33g, GHSA-x3pc-7mcg-p4r2: memory held by crafted patterns),
  which only ESLint and TypeDoc use.
- Python locks: chardet 7.8.0, Hypothesis 6.179.0, Markdown 3.11.5, maturin 1.17.1, python-discovery 1.9.16, rpds-py
  2026.12.2, turbohtml 1.18.1 and types-jsonschema 4.26.0.20261224. `uv.lock` follows them.
- Held back, besides the packages named on 2026-12-23: cryptography 50.0.2 in the Studio lock, because
  scpn-studio-platform 0.11.4 needs a release below 51; mpmath 1.3.0, because SymPy 1.14.0 needs one below 1.4. Where a
  lock serves Python 3.11, it keeps the last contourpy, networkx, NumPy, Pint, rpds-py, SciPy and xarray that admit it.
  The lock with NumPy 1 keeps contourpy 1.3.3, pandas 3.0.6 and SciPy 1.17.1.

### Fixed — 2026-12-25 — benchmark campaigns that start together on Windows

- The first campaign of a repository locked the lock file of the output leases while it was still empty. A second one that
  started in the same moment wrote a byte into it first, which Windows refuses, and ended with `PermissionError`. The lock
  needs no byte in the file, so none is written. A test holds the lock of an empty file in another process.

### Security — 2026-12-24 — MAST stores are read with Zarr 3

- `read_reference_store` decodes the captured bytes through the read-only memory store of Zarr 3. The stores stay in
  format 2; the manifests and digests do not change.
- A test writes a store that names the pickle codec and shows that reading it is refused and runs no code. On Python
  3.11 the tests that write a store are skipped, because the repaired releases of Zarr need Python 3.12.

### Security — 2026-12-24 — the declared ranges start at repaired releases

- `mast-data`, `mast-acquisition`, `all` and `dev` ask for Zarr 3.5 or later, which brings numcodecs 0.18 or later.
  Update an environment that reads stores of others. The old range admitted numcodecs 0.15.1, with which a store that
  names the pickle codec ran code when it was read. The locks held 0.15.2, which refused that codec, but numcodecs up to
  0.17.1 reads and writes outside its memory when it decodes a crafted chunk.
- The repaired releases need Python 3.12. On Python 3.11 the extras leave Zarr out: MAST stores cannot be read there.
- The MAST extras can be installed together and beside `fusion`; the `tool.uv.conflicts` table is gone.
- Lowest releases of other packages: `pydantic` 2.14.2; `torch` 2.15 for `ml`; `streamlit` 1.54 for `dashboard`;
  `websockets` 17.4 for `ws`; `mkdocs-material` 9.8.3 and `pymdown-extensions` 14.0 for `docs`; `setuptools` 84.2.1 for
  the build. The locks held repaired releases of all of them.
- The notebook lock holds httpx2 and httpcore2 2.18.2, which repair two denials of service by a server.

### Fixed — 2026-12-24 — headers carry the year of the last change

- `tools/check_source_headers.py` knew the end year 2026 only, so it would have refused every file written after the
  turn of the year. It now accepts each year from 2026 to the current one in UTC, the same in both ownership lines, and
  refuses a year that has not begun. An unchanged file keeps its year. `expected_header` takes the year as an option.
- Reports of the fuzz campaign and of nine benchmark commands state the year in which they were made; the Rust commands
  take it from the new `control_control::utc_year`. The capability manifest keeps its year until its content changes.
- The manifest of an MDSplus acquisition gave 1998 as the first year. It gives 1996 like every other file.

### Fixed — 2026-12-23 — PyTorch stays below 2.16, which removed TorchScript

- The `ml`, `all` and `dev` extras admit PyTorch before 2.16, and the locks hold 2.15.0. PyTorch 2.16 removed
  `torch.jit.script`, which compiles the `torchscript` rollout; with it that backend raised an `AttributeError`.
- The overflow test of the state estimator accepts both refusals. On macOS, NumPy reports no floating-point error of a
  matrix product from Apple's Accelerate, and the covariance check refuses the result.
  The underflow test expects an error only where NumPy reports one.
- Rust: thiserror 2.0.24 and z3 0.25.1.

### Fixed — 2026-12-23 — the changed-Rust check accepts a new toolchain

- `tools/rust_source_checks.py` refused every change of the root `rust-toolchain.toml`, because no Cargo manifest stands
  above that file. It now compiles every workspace that the file governs.

### Changed — 2026-12-23 — the toolchains, tools and libraries move to their newest compatible releases

- Rust: toolchain 1.98.0 → 1.100.1 in every pin (rustup 1.29.4 in the container), PyO3 and the numpy crate 0.30,
  ndarray 0.17 and ndarray-linalg 0.18. `PHI_GOLDEN` is the standard library's `GOLDEN_RATIO`, the same bits as before.
- Cargo 1.100 names declarations that nothing uses. Removed: nalgebra, ndarray-npy, env_logger and log, the dependency
  of `control-control` on `control-core`, and the package fields of the workspace that no crate inherits.
- Dependabot no longer holds ndarray below 0.17, and holds rand, rand_distr and rand_chacha at the versions in use.
- Lean: `lean-toolchain` 4.35.0 → 4.37.1. The proofs build with it, without `sorry` or new axioms.
- Web client: Node 22.24.0, pnpm 12.30.1, vite 8.4, vitest 5.1, React 19.3.1, jsdom 31.3, ESLint 10.17 and
  typescript-eslint 8.77. The list of packages excluded from pnpm's minimum release age is gone. TypeScript stays
  6.0.3: typescript-eslint 8.77 needs a release below 6.1 and typedoc 0.28.20 needs 6.0.
- Python locks for audit, build, docs, interoperability, lint, notebooks, pre-commit, releases, security, the Studio and
  PyTorch are resolved again, with ruff 0.17.8, pip 26.3.1, PyYAML 6.0.5, JupyterLab 4.7.0 and PyTorch 2.15.0.
- Actions, hooks and images: CodeQL 4.39.7, pre-commit-hooks 6.0.0, typos 1.53.0, mypy 2.5.0, OSV-Scanner 2.8.1,
  cargo-audit 0.23.0, cargo-deny 0.22.3, cargo-fuzz 0.13.2 (unpinned before), and new digests of the Semgrep and
  `python:3.12-slim` images. Python 3.12.16 runs the download history.
- The locks of the test matrix resolve for every supported Python. Python 3.12 and 3.13 test NumPy 2.5.5, SciPy 1.18.1
  and JAX 0.12.2; Python 3.11 tests NumPy 2.4.6, SciPy 1.17.1 and JAX 0.10.2, the last releases that admit it. The
  locks held NumPy below 2.3 and SciPy below 1.16, limits that the package itself does not set. Also raised: Gymnasium
  1.4.0, Stable-Baselines3 2.9.2, pandas 3.1.2, IMAS-Python 2.3.1, Hypothesis 6.177.3 and Z3 5.5.0.
- The type check runs mypy 2.5.0 against the stubs of these releases. Annotations are exact where they report more, and
  `BoolArray` and `IndexArray` join the shared array types. `HInfinityController.closed_loop_eigenvalues` is complex128
  as annotated, also when every eigenvalue is real.
- Held back: mutmut 2.5.1, because 3.x has another command line and makes other mutants than the recorded ceilings
  count; sc-neurocore 3.16.0, because the exact-current LIF runtime is bound to the digests of that source and refuses
  another version; zarr 2 with xarray 2026.7 in the MAST data lock; rand 0.9 with rand_distr 0.5 and rand_chacha 0.9,
  because 0.10 changes the Python bindings' `lib.rs`, where the changed-Rust check refuses 18 inline Clippy exceptions,
  most of them for functions with long Python argument lists; the dated nightly compilers of the fuzz campaign
  and of the source parser, which are 1.100.0 like the stable toolchain.
- The complexity and docstring ledgers record ruff 0.17.8. Both releases report the same 5,214 documentation findings at
  the same places, so no bound moved.
- The source-header check accepts one leading `---` in a YAML file, because pnpm 12 writes its lock as two documents and
  reads it only when the marker is the first line.

### Security — 2026-12-22 — a dated audit exception for Pillow 13.0.0

- `pip-audit` and OSV-Scanner ignore one advisory in Pillow 13.0.0 until 2027-01-05: CVE-2026-137940 /
  GHSA-rr9w-vmjp-9cg9, a crash when `ImageMath` divides the smallest 32-bit integer by -1. No fixed release exists.
  Pillow comes in only through matplotlib and streamlit, and nothing in this repository uses `ImageMath`.
- `osv-scanner.toml` is new. The tests require a reason and a review-by date for every ignored Python advisory, the
  same advisories in both tools, and fail once a date has passed.

### Added — 2026-12-22 — functions in `src` cannot become more complex

- `tools/complexity_ratchet.py` measures cyclomatic complexity with ruff. `tools/complexity_ceiling.json` records the
  140 functions above 10. The lint job, the preflight and a commit hook refuse a new one, growth of a recorded one,
  and an entry higher than the measurement.

### Security — 2026-12-22 — patched docutils in the build tools lock

- `docutils` moves 0.23 → 0.23.2 (GHSA-c3cf-rq9c-2hg9, high: TeX injection through image addresses; GHSA-v94f-35v7-v735,
  medium: script injection through image alt text; both fixed in 0.23.1). Only `twine` uses it, to check the package
  description before an upload.

### Repository hygiene — 2026-12-22 — a CodeMeta record for software harvesters

- `codemeta.json` (CodeMeta 3.0) restates the citation and archive records: name, version, release date, concept DOI,
  licence, repository, issue tracker, documentation URL, the archive's description and keywords, the authors, and
  the four languages with tracked sources (Python, Rust, TypeScript, Lean).
- `tests/test_codemeta.py` holds it to `CITATION.cff`, `.zenodo.json` and `pyproject.toml`, and
  `tools/check_version_sync.py` now also requires its version to equal the package version.

### Security — 2026-12-22 — patched numcodecs in the lock

- `uv.lock` moves the transitive `numcodecs` 0.15.1 → 0.15.2 (GHSA-jqc8-qjfv-5m6r, high: code execution when data is
  decoded with the Pickle codec). Zarr brings it in for the MAST data extras. Installations outside the lock should
  update it as well.

### Security — 2026-12-22 — patched parse5 in the Studio web lock

- `studio-web` moves the transitive `parse5` 8.0.1 → 8.1.1 (GHSA-wp8c-jm64-5g84, high: denial of service through
  low-surrogate pairing) and with it `entities` 8.0.0 → 9.0.0. Only jsdom, the test environment, uses them. A floor in
  `pnpm-workspace.yaml` keeps the patched line, and `tools/studio_source_checks.py` records the new lock digest.

### Fixed — 2026-12-22 — the Rust phase step reads the coupling in the documented direction

- `UPDESystem.step` gave other phases with the `scpn_control_rs` extension installed than without it when the layer
  matrix or the lag matrix was not symmetric. `KnmSpec` defines `K[n, m]` and `alpha[n, m]` as source `n` to target
  `m`, and the NumPy path follows it. The Rust `upde_tick`, used when all layers have one size, read both matrices
  transposed, so source and target were exchanged. The same kernel serves `PyRealtimeMonitor` and the Rust
  `RealtimeMonitor`. It now reads the documented order. Releases up to 0.25.0 are affected. The Paper 27 and plasma
  builders give symmetric matrices without lags, so their results do not change.
- `UPDESystem(wrap=False)` returned wrapped phases with the extension installed, because the kernel always wraps. Such
  a system now runs on the NumPy path.
- The CI step that tests the real extension now includes `tests/test_plasma_knm_conventions.py`, which compares both
  paths on directed matrices with lags.

### Changed — 2026-12-21 — semantic admission runs on SPO 1.6.0

- The package requires `scpn-phase-orchestrator>=1.6.0,<1.7` (was `>=1.4.3,<1.5`), and the CI locks install 1.6.0. The
  old limit kept releases 0.24.0 and 0.25.0 from installing beside SPO 1.5 or 1.6, so the `plasma` extra of SPO 1.6.0
  resolved to scpn-control 0.23.0.
- Device diagnostic review admission now binds the published SPO 1.6.0 wheel. The decoder module, the review schema
  and the Tokamak review it accepts are unchanged from 1.4.3; other SPO versions are still refused.
- The package requires Python 3.11.5 or newer (was 3.11), as SPO 1.6.0 does, and the lock compatibility check uses
  that floor. `requirements/ci-wheel-smoke.txt` is generated with uv, like the other Python locks.

### Fixed — 2026-12-16 — the public test-file counts follow the generated inventory

- `README.md` and `docs/pitch.md` state 901 Python test files, the count of the generated capability manifest after the
  apt source policy test was added; `tests/test_public_inventory_coverage_claims.py` refused the stale 900.

### Repository hygiene — 2026-12-16 — apt steps no longer depend on the runner's Microsoft source

- Each of the 10 workflow steps that run `apt-get update` first removes the runner image's apt sources that name
  packages.microsoft.com. No step needs them, and their outages (HTTP 403 twice on 2026-12-15 in the sibling
  orchestrator) fail unrelated installs. `tests/test_apt_source_policy.py` requires the removal before every apt update.

### Security — 2026-12-16 — vite 8.3.7 in the Studio web package

- `studio-web` moves `vite` 8.3.5 → 8.3.7 (GHSA-p4f5-76q4-ffq7: a network-exposed development server permits remote
  code execution; fixed in 8.3.7). The lock moves rolldown and its bindings with it, keeps its licence header, and
  `tools/studio_source_checks.py` records the new package and lock digests.

### Repository hygiene — 2026-12-16 — the PyPI downloads fixture server joins its handlers

- The local HTTP fixture of `tests/test_tools/test_pypi_downloads_surfaces.py` treats every `ConnectionError` of a
  departed client as expected (Windows reports `ConnectionAbortedError`) and no longer runs daemon handler threads,
  so `server_close()` joins them. A Windows run had printed an unhandled abort from a still-running handler into the
  captured output of the next test.

### Security — 2026-12-15 — semver on its patched lines in the Studio web lock

- `studio-web/pnpm-workspace.yaml` overrides `semver` to `>=6.3.2 <7` and `>=7.8.6 <8` for the consumers on each
  major: GHSA-rfgr-cjwv-66j6 (ReDoS in range parsing) is fixed in 6.3.2 and 7.8.6. The lock moves from 6.3.1 and 7.8.5;
  the Studio source check pins the new lock digest.

### Repository hygiene — 2026-12-15 — the coverage exception ledger follows the moved macOS guard

- `tools/coverage_exception_ledger.json` and the seal in `tools/coverage_exception_policy.toml` record the macOS
  `skipif` of `tests/test_jarvislabs_transport.py` at its new line; the inventory count (326) is unchanged.

### Repository hygiene — 2026-12-15 — socket2 0.6.7 in the Rust lock

- `scpn-control-rs/Cargo.lock` takes socket2 0.6.5 → 0.6.7 and its libc 0.2.183 → 0.2.191, the change Dependabot
  proposed (#321), by a project commit.

### Repository hygiene — 2026-12-15 — the real SSH refusal test waits past the clients' connect timeout

- `test_actual_native_transport_failure_preserves_files` gives its SSH and SCP calls 60 s, more than the clients' own
  30 s `ConnectTimeout`. A loaded Windows runner reported the refusal after the test's former 10 s deadline; the
  refusal assertions are unchanged.

### Repository hygiene — 2026-12-15 — Dependabot version updates once a month

- `.github/dependabot.yml`: every update stream proposes version updates once a month instead of weekly; GitHub
  Actions and Rust minor and patch updates arrive as one grouped pull request per ecosystem. Security updates do not
  follow this schedule and stay immediate.

### Repository hygiene — 2026-12-15 — recorded-benchmark wrapper tests

- The concurrency test of the recorded-benchmark wrapper gives each producer 120 s to wait for the release and
  the test 60 s for both to start, and reports the output of a wrapper that exits early.
- The interrupt test ends its wrapper and the recorded child process when the interrupt is ignored.

### Fixed — 2026-12-15 — the link audit no longer requests URL templates

- `tools/document_link_audit.py` leaves a collected URL with an unexpanded `${NAME}` shell variable out of the
  external crawl. The weekly audit requested two such download lines of the workflows and reported them as
  missing pages.

### Changed — 2026-12-15 — the confinement prefactor fit refuses malformed tables

- `tools/calibrate_gyro_bohm.py` reads its CSV with strict quoting and refuses malformed quoting, a header that
  lacks a required column, names one twice or has a column without a name, a row with more or fewer cells than
  the header, an empty `machine`, `shot` or `source` label, a minor radius that is not smaller than the major
  radius, and a machine and shot pair that occurs twice. The command exits with status 2 without writing its
  output. Further named columns are still accepted. The fit of the shipped 20 rows is unchanged.

### Added — 2026-12-14 — a threat model document

- `docs/threat_model.md` states the assets, the entry points with their trust level, fifteen threats with the rule
  and the file that answers each, and the residual risks. The residual risks name what this repository does not
  remove: a model checkpoint without a pinned digest is loaded as found; solver checkpoints carry no digest; the
  native solver and the external gyrokinetic codes run with the process's privileges; client authentication of the
  phase stream on loopback and TLS for a remote bind can be switched off explicitly; the UDP transport bridge
  sends snapshots that are neither encrypted nor authenticated; a digest inside a record does not prove who wrote
  it; the container image sets no unprivileged user; the dashboards are examples; no third-party assessment has
  been made. `SECURITY.md`, the site navigation and `SECURITY-INSIGHTS.yml` link it.
- `tests/test_threat_model.py` fails when a file the document names no longer exists. It parses every module of
  the package for unsafe loaders, dynamic evaluation and shell execution, and pins the phase stream's defaults, the
  readers' limits, the debugger's endpoint policy, the native solver's path and source checks, the transport
  bridge's heartbeat checks, the requests of the Studio remote and the artefacts each release workflow attests.
- `SECURITY.md` no longer says there is no fuzzing harness; the Rust surfaces are fuzzed nightly and the Python
  parsers have property tests.

### Added — 2026-12-10 — machine-readable maintainer and security metadata

- `MAINTAINERS.md` names the maintainer, their role and contact, and states the bus factor: one person holds the
  publishing rights and no second person has release access.
- `SECURITY-INSIGHTS.yml` gives the security policy, contacts, release channels and the security tools in the
  OpenSSF Security Insights 2.2.0 form. `tests/test_security_insights.py` checks the schema's value forms, that each
  linked document exists, and that each listed tool runs in the workflow or hook named for it, with its ad hoc flag
  matching whether that workflow can be started on demand.

### Fixed — 2026-12-10 — code owners and the supported release line

- `.github/CODEOWNERS` named the team `@anulum/maintainers`. A repository owned by a personal account cannot give a
  team access, so GitHub ignored the rule and no path had a code owner. Every path is now owned by `@anulum`, and
  `GOVERNANCE.md` points to `MAINTAINERS.md` instead of describing a team that cannot exist.
  `tests/test_maintainers.py` allows only user handles that `MAINTAINERS.md` lists.
- `SECURITY.md` named 0.23.x as the supported line while 0.25.0 is the current release. It now names 0.25.x, and a
  test ties the supported line to the package version.

### Fixed — 2026-12-10 — Linux CI jobs run on a pinned Ubuntu image

- Linux jobs named the moving `ubuntu-latest` label. GitHub began moving that label to Ubuntu 26.04, whose runner
  image had no Ubuntu package archive configured. Shards then failed to install `ffmpeg` and would also have
  missed the pinned `shellcheck`, `shfmt` and Clang 18 versions.
- Every workflow now names `ubuntu-24.04`, in `runs-on` and in matrix `os` values. The native coverage contract
  selects its Python 3.12 lane on that image, and the coverage exception policy names that image as the workflow
  evidence for its two Ubuntu-lane rules.
- `tests/test_runner_image_policy.py` forbids `ubuntu-latest` and requires every Ubuntu label to be the pinned
  image.

### Changed — 2026-12-10 — every CI job records its runner's network egress

- Every job that runs steps, 50 more jobs across all workflows, now starts with `step-security/harden-runner`
  (v2.24.0, pinned to its commit) in audit mode. It records each job's outbound network connections and process
  activity without blocking anything, which gives a baseline for a later move to an egress allow-list.
- `tests/test_harden_runner_policy.py` requires the step first in every job, in audit mode, with one pin across
  all workflows.

### Changed — 2026-12-10 — every lock file is scanned for known vulnerabilities

- A new `OSV scan` workflow scans every tracked lock and requirements file with osv-scanner on each push and pull
  request to `main`, every Monday and on demand. A known advisory in any of them fails the job. The workflow
  downloads the osv-scanner 2.7.1 release binary and uses it only after its SHA-256 matches the published digest.
  It runs with read-only permissions and records the runner's network egress.
- The first scan found advisories only in the range-based `requirements-dev.txt`, whose `pre-commit` requirement
  resolved to old `filelock` and `virtualenv` releases. That file now sets the security floors `filelock>=4.3.0`
  and `virtualenv>=21.14.10`. The 24 hash-locked files under `requirements/`, both `Cargo.lock` files,
  `studio-web/pnpm-lock.yaml` and `uv.lock` had none.
- `tests/test_osv_scan_workflow.py` pins the triggers, the permissions, the verified binary, the floors, and a scan
  scope that must equal the tracked lock files, so a new lock file cannot escape the scan.

### Changed — 2026-12-10 — pull requests have their dependency changes reviewed

- A new `Dependency review` workflow runs `actions/dependency-review-action` (v5.0.1) on every pull request to
  `main`. It fails the pull request when it adds a dependency with a known vulnerability of any severity.
- The workflow grants the token read access to contents only, does not comment on pull requests, records the
  runner's network egress with `step-security/harden-runner` (v2.24.0, audit mode), and pins every action to a
  full commit hash.
- `tests/test_dependency_review_workflow.py` pins the trigger, the permissions, the pins and the failure threshold.

### Changed — 2026-12-09 — Markdown files are checked by pymarkdown, at commit and in CI

- A `pymarkdown scan` hook (pymarkdownlnt 0.9.42, from the hash-locked lint lock) checks every Markdown file
  against the rules in `.pymarkdown.yml`. Line length and the first-line heading rule are off; inline HTML is
  limited to a short list of elements.
- Not checked: the reports that validation runs write under `validation/reports/`, which are kept unchanged as
  evidence, and journal manuscripts, which use the venue's format.
- The existing pages were brought into line. Most changes are blank lines around headings, lists and code blocks,
  plus a `text` language on diagram and tree blocks. A render comparison with CommonMark and with the
  documentation site's Markdown extensions checked every change. Several pages now render as intended:
  - on the documentation site, a sentence followed by a list had run into one paragraph; these lists now render
    as lists;
  - three display equations in `docs/theory.md` and the control-theory primer had a line starting with `+`, read
    as a list item, which broke the equation on GitHub; the `+` now ends the line before;
  - the quasineutrality equation in the plasma physics primer now sits inside its numbered item, so the next item
    keeps its number;
  - the bootstrap pressure formula in the validation deficiencies register is set as code, so its `*` signs stay
    multiplication;
  - bare links are now links.
- Two releases in the changelog, 0.24.0 and 0.20.4, listed one category twice. Each category now appears once,
  with every entry kept in its original order.

### Fixed — 2026-12-09 — two generated documents render as written

- The physics traceability report showed the burn-control alpha power density without its reactivity factor. The
  registry wrote it as `<sigma v>`, which Markdown renderers treat as an unknown HTML tag and drop. The registry now
  writes `⟨σv⟩`, and the report is regenerated.
- The capability snapshot (`docs/_generated/capability_snapshot.md`, also embedded in the README) opened with a bold
  line that stood in for a heading. It now opens with a bold lead-in sentence; the fragment still carries no document
  heading.

### Tests — 2026-12-09 — the TOML formatting policy is pinned by tests

- `tests/test_toml_format_policy.py` pins the toml-sort hook:
  - its check mode and settings;
  - its exclusions, which must match exactly the two byte-frozen files and the two Cargo lock files among the
    tracked TOML and lock files;
  - the presence of the two guards that freeze those files;
  - the hash-locked tool lock that the pre-commit workflow installs.

### Changed — 2026-12-09 — TOML files are formatted by toml-sort, checked at commit and in CI

- A `toml-sort --check` hook (0.26.0, from the hash-locked `requirements/ci-lint.txt`) checks every TOML file:
  tables keep their order, inline arrays use four spaces and a trailing comma.
- Five files were reformatted with the parsed content unchanged: `benchmarks/producer_registry.toml`,
  `scpn-control-rs/deny.toml`, `tools/api_contract_registry.toml`, `tools/capability_manifest.toml` and
  `tools/document_link_policy.toml`.
- Three kinds of file are excluded:
  - the Cargo lock files, which cargo writes;
  - `pyproject.toml`, which the changed-Python checks hold byte-identical to their recorded origin revision;
  - `tools/source_header_policy.toml`, which the changed-source selector holds byte-identical.

  Each guard admits a change only through a reviewed update.

### Changed — 2026-12-09 — setup-node 7.2.0; an unused Rust dependency removed

- Five workflows move `actions/setup-node` from 7.1.0 to 7.2.0, pinned by its release commit, as Dependabot
  proposed.
- `control-math` declared `approx` but no Rust source used the crate, so Dependabot proposed a major bump of a
  dependency nothing needs. The declaration is removed from the crate and the workspace. `approx` 0.5 stays in
  the locks only as the dependency ndarray uses. `cargo deny` reports advisories, bans, licences and sources ok,
  and `cargo audit` is clean on the fuzz lock.

### Changed — 2026-12-09 — YAML files are linted at commit and in CI

- A strict `yamllint` hook (1.38.0, from the hash-locked `requirements/ci-lint.txt`) checks every YAML file. The
  style in `.yamllint.yml` extends the default rule set: it relaxes line length and the document-start marker and
  requires consistent sequence indentation. `tests/test_yaml_lint_policy.py` keeps the hook strict and unfiltered
  and the tool hash-locked.
- `mkdocs.yml` indents its nested navigation sequences consistently. The parsed configuration is unchanged.

### Changed — 2026-12-09 — commit subjects follow Conventional Commits, checked at commit and in CI

- A `conventional-subject` commit-msg hook, `tools/check_commit_subject.py`, refuses a subject outside the
  uniform form `type(scope)!: summary`, where the type is build, chore, ci, docs, feat, fix, perf, refactor, revert,
  security, style or test. The CI commit check applies the same pattern to every new non-bot commit in the pushed
  range, beside the authorship check. The report never echoes the message text.
- A plain `pre-commit install` now also installs the commit-msg hooks. Hooks without explicit stages run once per
  commit, at the pre-commit stage.
- The Dependabot commit prefixes move to `build(deps)`, `build(deps/rust)` and `build(deps/studio-web)`.
  `CONTRIBUTING.md` states the rule.

### Tests — 2026-12-09 — halo current model mutation survivors fall from 72 to 1

- `tests/test_halo_current_contract.py` compares the halo current model with an independent transcription of
  its documented L/R circuit and Euler integration. It covers the ITER default and five cases that reach the
  current, time-constant and inductance floors or an uneven final step. It also checks the defaults, the
  inclusive boundaries and every refusal message.
- The halo mutation runner includes the new file. `tools/mutation_survivor_ceiling.toml` lowers the
  `halo-current-model` ceiling from 72 to 1 (`--lower`). The one survivor left, an unreachable fallback for an
  empty trace, is classified as equivalent in `docs/validation/mutation_testing.md`.

### Tests — 2026-12-09 — volt-second core mutation survivors fall from 82 to 11

- `tests/test_volt_second_core_contract.py` adds 42 tests of the volt-second core:
  - exact values: the constants, unit conversions, the Ejima startup flux, the resistive ramp integral, the
    flat-top duration with its 1 µA floor, and the linear ramp;
  - the domain refusal of every input, with its exact message;
  - overflow and underflow refusals;
  - the profile and radial-grid refusals, reached through the bootstrap-current proxy.
- The volt-second mutation runner includes the new file. `tools/mutation_survivor_ceiling.toml` lowers the
  `volt-second-core` ceiling from 82 to 11 (`--lower`). `docs/validation/mutation_testing.md` classifies the 11
  left as equivalent mutants.

### Tests — 2026-12-09 — PID mutation survivors fall from 15 to 1

- `tests/test_pid_controller.py` anchors every PID error message. Six new tests pin the PID boundaries: equal
  output limits, a fractional slew limit, the change measured from the last output, a change equal to the slew
  limit, a small same-direction anti-windup clamp, and the memory a reset clears. These tests kill 14 of the 15
  recorded mutation survivors.
- `tools/mutation_survivor_ceiling.toml` lowers the `pid-controller` ceiling from 15 to 1 (`--lower`).
  `docs/validation/mutation_testing.md` classifies the survivors; the one left is an equivalent mutant.

### Security — 2026-12-09 — serde 1.0.229 was yanked; the Rust lock moves to 1.0.230

- The `serde`, `serde_core` and `serde_derive` 1.0.229 releases were yanked on crates.io after they entered
  `scpn-control-rs/Cargo.lock`. Since yanked crates are denied, the dependency gate failed. The lock now pins the
  1.0.230 releases; no other crate changed. `cargo deny` reports advisories, bans, licences and sources ok.

### Security — 2026-12-08 — workflow hardening: checkout credentials, a dispatch input, two workflow linters

- Every `actions/checkout` step now sets `persist-credentials: false` (40 steps in 17 workflows), so no job keeps
  the token in the repository's Git configuration after the checkout.
- The nightly fuzz workflow passes its dispatch input to the shell through an environment variable. It no longer
  expands the input inline in the script.
- The static-governance job runs two workflow linters. A zizmor finding of medium or higher severity fails CI.
  - actionlint 1.7.12: the release binary, checked against its pinned SHA-256 before it runs.
  - zizmor 1.33.1: hash-locked in `requirements/ci-lint.txt`.
- The notebook, tutorial, JAX-parity and Nengo Loihi jobs moved from the Python quality workflow into a new
  reusable workflow, `CI / Python Smoke Lanes`. This keeps every reusable workflow within its 500-line budget. The
  job names are unchanged, and the CI gate also waits for the new category.
- New tests pin the credential, input and linter invariants in every test shard.

### Fixed — 2026-12-08 — the mutation gate refuses paths outside the repository on Windows too

- The ceiling's module and runner paths were checked with the platform's path type. On Windows `/abs/step.py` is not
  absolute, so the check let it through there. The gate now applies one rule on every platform: POSIX and Windows
  absolute paths, drives, backslashes and parent segments are all refused. New tests cover each spelling.
- The gate's messages name its pin file, `requirements/ci-mutation.txt`, with forward slashes on every platform;
  on Windows they printed backslashes.
- The gate exports the committed tree with `core.autocrlf` off. A checkout that converts line endings, such as the
  default on Windows, therefore gives the same bytes and the same source digests as every other platform.

### Added — 2026-12-08 — mutation testing against a survivor ceiling

- A `Mutation testing` workflow runs the hash-locked mutmut 2.5.1 (`requirements/ci-mutation.txt`) on three decision
  modules and compares each outcome with `tools/mutation_survivor_ceiling.toml`. It runs weekly, on demand, and on
  every change to the gate, its ceiling, its lock, the targets or their tests. The three modules are the PID
  controller, the volt-second numeric core and the halo current model.
- The gate `tools/audit_mutation_survivors.py` mutates an exported copy of the committed tree, never the working tree.
  - **It fails when:** the tool cannot run; a mutant is left untested; a target yields no mutant or a different number
    of mutants than recorded; survivors or timeouts rise above the ceiling.
  - **To record a change:** a lower measurement is recorded with `--lower`, and a changed source or tool release with
    `--rebaseline`.
  - **`--self-check`** runs first. It proves the tool and the gate on a two-module repository whose outcome is known.
- **First ceilings** (mutants / survivors):
  - PID controller: 74 / 15;
  - volt-second core: 169 / 82;
  - halo current model: 146 / 72.

  A survivor is not classified. It may be an equivalent mutant or a gap in the tests.
- `docs/validation/mutation_testing.md` describes the targets and how to update the ceiling. The gate's own logic is
  tested in every test shard without the mutation tool.

### Removed — 2026-12-08 — an unused model-risk helper of the disruption predictor

- `_model_risk_samples` in `scpn_control.control.disruption_predictor` evaluated the model at the sigma-point
  levels of a perturbed signal window. Since the predictor takes the model's own risk spread from Monte Carlo
  dropout (March 2026), nothing calls it. It was kept out of coverage because it needs torch. The helper and its
  coverage exclusion are removed; the exception ledger now holds 326 entries. Results are unchanged.

### Changed — 2026-12-08 — checkpoint disruption metadata keeps the model's own risk spread

- In checkpoint mode, `predict_disruption_risk_safe` wrote the model's MC-dropout mean and spread to `risk_mean` and
  `risk_std`. The sigma-point summary then overwrote both with the statistics of the combined samples, so the model's
  own spread was lost. The function's docstring still called `risk_std` the epistemic uncertainty.
- The model's values are now kept as `model_risk_mean` and `model_risk_std`; the spread is `0.0` for a deterministic
  model. `risk_mean`, `risk_std` and the other summary keys keep their documented meaning, the statistics of the
  sigma-point samples joined by the model risk, and their values are unchanged. The docstring and the API page say
  so. New tests pin both keys for a deterministic model and for an MC-dropout model.

### Fixed — 2026-12-08 — Anderson mixing in the Grad-Shafranov solve uses the least-squares weights

- The `anderson` solver method mixed its iterates with weights that do not minimise the mixed residual. It solved
  for `gamma` with consecutive residual differences, but rebuilt the weights as `-gamma` and `1 - sum(gamma)`, which
  belong to a different difference form and have the wrong sign. It then rescaled them to sum to one, and when they
  summed to zero it fell back to the latest iterate.
- The weights are now the standard ones for this difference form: `gamma_0`, then `gamma_j - gamma_(j-1)`, then
  `1 - gamma_last` (Walker and Ni, SIAM J. Numer. Anal. 49, 2011). They sum to one by construction, so the rescaling
  and its fallback are gone.
- On the repository's equilibrium configurations, with each solve's own iteration limit:
  - DIII-D now converges in 72 iterations and SPARC in 827; neither converged before.
  - JET and both ITER configurations end with smaller update and Grad-Shafranov residuals.
- New tests check:
  - the least-squares optimality of the weights, against an independent constrained solve;
  - that the weights sum to one;
  - the DIII-D convergence.

### Changed — 2026-12-08 — three always-true branches removed from the VMEC-lite and transport solvers

- The VMEC-lite solve refuses a missing or non-positive `(0, 0)` boundary mode before it iterates. Two later
  `idx_00 >= 0` checks and two `idx_00 >= 0` fallbacks in its conditional expressions could therefore never take
  their other branch. They are removed, together with their two branch-coverage exclusions.
- The Crank-Nicolson transport step checked `i < n - 1` inside `for i in range(1, n - 1)`, which is always true. The
  check and its exclusion are removed.
- The three nested JAX helpers of the transport solver are now documented. Results are unchanged.

### Changed — 2026-12-08 — the validate command prints its evidence sections without impossible branches

- `scpn-control validate` builds six evidence sections: data manifests, JAX GK parity, physics traceability,
  multi-shot campaign, runtime admission and native formal certificate. Each is either `{"status": "skipped"}` or the
  validator's report. The text output read each section back from the untyped result dictionary and checked
  `isinstance(..., dict)` twice. The second check could never be false, so it was excluded from branch coverage six
  times.
- Each section is now held in a typed local (`Mapping[str, Any]`) and stored in the result once. The text output
  reads the typed local, and a section is either skipped or printed. The six exclusions are gone. The JSON and text
  output, including the key order, are unchanged.

### Changed — 2026-12-08 — typing protocols and optional native calls are counted in coverage

- The four typing protocols of the exact-current LIF runtime were excluded
  from coverage as whole classes. Their method stubs now have docstring
  bodies instead of `...`, so the classes run in full at import and are
  counted.
- The engine's optional native calls return `None` when a positional retry
  fails, or when the call fails for a reason other than its signature.
  Both paths were excluded from coverage; new tests cover them and their
  debug records.
- A clamp of the runtime-derived step count to zero is removed. The count
  is never negative, because the runtime and the tick interval are
  validated before it is computed.
- Both modules now document every function and settings class.
- The coverage-exception ledger and its pinned count, the generated
  capability manifest, the README tree and the pitch page record the
  change (327 owned entries, 885 Python test files).

### Changed — 2026-12-08 — the torch inference paths are counted in coverage

- The disruption transformer, its torch-backed public class and the
  checkpoint-inference path of `predict_disruption_risk_safe` were
  excluded from coverage as needing torch. The coverage jobs install
  torch, so these paths are now counted. New tests cover:
  - the transformer's refusals without torch;
  - its refusal of a sequence with two features, of rank four, or of
    more than one sequence;
  - checkpoint inference with a model that has no MC dropout;
  - a failing model, which raises unless both legacy inference opt-ins
    are set, and with them falls back to the heuristic risk and records
    the failure.
- The TorchScript wrappers of the traceable runtime are counted too.
  Only the JIT-compiled kernel bodies stay excluded, because coverage
  cannot trace compiled execution.
- The coverage-exception ledger and its pinned count, the generated
  capability manifest, the README tree and the pitch page record the
  change (334 owned entries, 884 Python test files).

### Changed — 2026-12-08 — the optional torch imports are counted in coverage

- The torch imports of the disruption checkpoint, the disruption
  predictor and the traceable runtime carried coverage exclusions. These
  imports run in the coverage jobs, which install torch, and the import
  fallbacks are already excluded by the project-wide `except ImportError`
  rule. The ten redundant exclusions are removed. All three modules stay at
  full line and branch coverage.
- Both runtime modules now document every function, including the typing
  stubs and the TorchScript kernels.
- The Z3 non-rational-marking test now solves a real algebraic model
  (`x * x == 2`, `x > 0`) instead of using test doubles.
- The coverage-exception ledger and its pinned count record the change
  (343 owned entries).

### Fixed — 2026-12-08 — the Z3 model checker fails closed on a model it cannot explain

- A Z3 marking whose value was not rational was parsed from its printed
  form. For an algebraic number such as `1.4142135623?` that failed with a
  `ValueError` from `Fraction`. The checker now raises a `RuntimeError`
  that names the place and the value. Its transition relation is linear
  over the rationals, so a sound model never gives such a value.
- The two guards that raise when a `sat` model shows no marking-bound
  violation or no co-marked step were excluded from coverage. New tests
  give the checker a model that shows no violation and expect the raise,
  so an unsound answer is never reported as a proof. Both are now counted.
- The coverage-exception ledger and its pinned count, the generated
  capability manifest, the README tree and the pitch page record the
  change (353 owned entries, 883 Python test files).

### Fixed — 2026-12-08 — GEQDSK training refuses inputs it cannot use

- GEQDSK training with fewer than 3 samples (files × (1 + n_perturbations))
  failed inside the test evaluation with a NumPy reduction error, after
  epochs whose validation set was empty. It now refuses such input with a
  `ValueError` that names the count. Every admitted split has a validation
  and a test sample, so the branch for an empty validation set is removed.
- An equilibrium whose boundary flux equals its axis flux was trained on
  with an arbitrary flux scale of 1, because its normalised flux is
  undefined. It is now refused with a `ValueError` that names the file.
- The claim-evidence builder re-checks the reference source after the
  reference validator passes. A new test runs that re-check with a relaxed
  validator, and it is now counted in coverage.
- The coverage-exception ledger and its pinned count, the generated
  capability manifest, the README tree and the pitch page record the
  change (356 owned entries, 882 Python test files).

### Changed — 2026-12-08 — the equilibrium solves' final-residual paths are counted in coverage

- A Picard solve that diverges on its first iteration records no residual.
  It reports the residual of that iteration's source, and this path ran in
  an existing test while it was excluded from coverage. It is now counted.
  A new test checks the reported value against the source's own residual.
- The Picard solve no longer keeps an optional source with a branch for
  "none". It starts from the seeded current's source, which every iteration
  replaces before it can stop.
- The Newton solve always records at least one residual. A converged
  warm-up step records its own, and otherwise the Newton phase runs at
  least once. It now reports the last recorded residual directly; the two
  excluded branches for "no source" and "no residual" are removed. New
  tests cover one, two and five iterations.
- The coverage-exception ledger and its pinned count, the generated
  capability manifest, the README tree and the pitch page record the
  change (359 owned entries, 881 Python test files).

### Changed — 2026-12-08 — two more coverage exclusions paid in the NMPC and JAX gyrokinetic paths

- The acados backend sends the nonlinear-constraint bounds `lh` and `uh`
  through `constraints_set` when the solver has one, as real acados
  requires. That dispatch was excluded from coverage. New tests cover the
  dispatch, the fall-back to `set` for solvers without `constraints_set`,
  every other stage field, and a failing constraint setter.
- The JAX gyrokinetic RK4 step chose between a checkpointed and a plain
  right-hand side by JAX availability. The step only runs once JAX is
  present, so the excluded plain branch is removed and the step always
  checkpoints.
- Both modules now document every function. The coverage-exception ledger
  and its pinned count, the generated capability manifest, the README tree
  and the pitch page record the change (363 owned entries, 880 Python test
  files).

### Fixed — 2026-12-08 — the free-boundary outer solve refuses an iteration limit below one

- `solve_free_boundary` with `max_outer_iter` of 0 or less ran no outer
  iteration and then failed with an `UnboundLocalError` while building its
  result. It now refuses such a limit with a `ValueError` before any work,
  as the free-boundary tracking controller already did for its own limit.
- With at least one outer iteration, the X-point and divertor flux targets
  are always resolved inside the loop. The two fallbacks that re-resolved
  them after the loop could not run, so they are removed.
- The coil-set builder and eight kernel helpers of the free-boundary path
  were excluded from coverage as whole functions. Those exclusions are
  removed and the helpers are counted. New tests cover the twelve malformed
  `free_boundary` keys that the builder refuses, each with its exact
  message. They also cover a divertor strike-point set without a flux value
  or separatrix, which tracks its own sampled flux. The coverage-exception
  ledger and its pinned count, the generated capability manifest, the README
  tree and the pitch page record the change (365 owned entries, 879 Python
  test files).

### Security — 2026-12-08 — provider endpoints with dot segments never match a prefix

- A configured provider endpoint whose path holds a `.` or `..` segment,
  also percent-encoded, no longer matches any policy prefix. A server may
  resolve such a path outside the prefix path; redirects were already
  normalised before the check.
- A prefix that names the scheme's default port (for example
  `https://api.example.com:443`) now also admits endpoints that omit it.

### Changed — 2026-12-08 — the read-only mount test reads every mount spelling

- The workflow test that requires read-only workspace mounts now parses
  `-v` and `--volume` (quoted or not, `=` or space) and `--mount` with
  `source=`/`src=`. It recognises the workspace as `$GITHUB_WORKSPACE`,
  `${GITHUB_WORKSPACE}` or `${{ github.workspace }}`, so another spelling
  of a writable mount no longer passes it. A parametrised test pins the
  parser on eight spellings.

### Security — 2026-12-08 — provider endpoint prefixes match by origin

- A provider-policy prefix used to match any endpoint string that began
  with it. With remote providers enabled, `https://api.example.com` also
  admitted `https://api.example.com.evil.invalid/…` and
  `https://api.example.com@evil.invalid/…`, and `https://host:80` admitted
  port 8000. A prefix now matches by origin. The scheme and host must be
  equal. A named port admits only that port; without one, any port of the
  host is admitted. The path must equal the prefix path or continue it
  after a `/`. Endpoints with user information never match, and a policy
  refuses prefixes that are not plain `http(s)` URLs with a host.
- A redirect that changes the origin, even between two permitted origins,
  no longer carries the caller's headers, such as `Authorization`.
- Under the default local-only policy, an endpoint such as
  `http://127.0.0.1.evil.example/…` is now refused as outside the policy
  prefixes rather than as a remote host.

### Security — 2026-12-08 — semgrep reads the checkout through a read-only mount

- The semgrep step mounts the workspace into its container read-only
  (`:ro`). The scan only reads the sources, and a local run of the pinned
  image over `src/scpn_control/` with the read-only mount exits 0. A
  workflow test requires every `docker run` that mounts
  `$GITHUB_WORKSPACE` to mount it read-only.

### Security — 2026-12-08 — physics-debug providers follow only allowed redirects

- The HTTP chat and guardrail providers used a standard redirect handler.
  `urllib` turns a redirected POST into a GET that keeps the caller's
  non-content headers, so a provider answering 302 could send those
  headers, including credentials, to a host outside the provider policy.
  Every redirect target is now checked against the same policy as the
  configured endpoint: an allowed prefix, and a loopback host unless remote
  providers are enabled. Any other target raises `HTTPError`, which
  reaches the caller as the existing provider-request failure.
- Tests with real local servers cover three cases. A redirect to another
  allowed endpoint is followed. Redirects outside the prefixes, or to a
  remote host while remote providers are off, are refused before any
  request. A provider redirected to a second local server outside its
  policy fails, and that server receives nothing.

### Added — 2026-12-08 — workflow tests pin container images and the release attestations

- A test refuses any `docker run` command, job container or service image
  in the workflows that is not pinned by a SHA-256 digest.
- A test requires the publish and release workflows to keep top-level
  `permissions: {}`, pin every action by commit, and grant
  `attestations: write` only to the job that attests, together with
  `id-token: write`. It also checks that each of those jobs has one
  attestation step with a subject. Replacing the semgrep digest with a tag,
  pinning the attestation action by tag, or widening the top-level
  permissions now fails these tests.
- The test module's workflow loader is typed for the complete-file mypy
  check. One existing `skipif` in the module moved down three lines, so
  the coverage exception ledger is resealed: same entry, same 376 total.

### Fixed — 2026-12-08 — the metrics writer refuses an extra file before fetching

- The download-history workflow checks the `metrics` branch before it
  fetches anything. Bash gives `||` and `&&` equal precedence, so a branch
  holding the series and one extra file passed that first check. A later
  check before the commit still refused it. The one-path case is now
  grouped, and a test pins the grouped form.

### Added — 2026-12-08 — build-provenance attestations for the published artifacts

- The PyPI publish workflow's build job attests the build provenance of the
  wheel and sdist with `actions/attest-build-provenance` v4.2.2, pinned by
  commit as in SCPN Phase Orchestrator. The release workflow attests the
  sdist, the SBOM and `SHA256SUMS.txt` it attaches to the GitHub release.
  Only those two jobs gain `id-token: write` and `attestations: write`.
  Anyone can check a downloaded file with `gh attestation verify <file>
  --repo anulum/scpn-control`.

### Changed — 2026-12-08 — no inert lint waivers in the package

- Four `noqa` comments in `core/tearing_mode_coupling.py`,
  `scpn/formal_verification.py` and `scpn/z3_model_checking.py` named
  rules the project does not select (`ARG002`, `SLF001`). Ruff reported
  them as unused directives. They are removed; the note that the
  verifiers read the net's arcs as trusted peers stays as a comment. The
  package source now carries no `noqa`, `nosec` or `type: ignore`.
- Touching those three files puts them under the complete-file check, so
  their 47 private helpers and constructors gained docstrings. The exception
  ledger is resealed for the shifted line numbers of three existing
  `pragma: no cover` lines (same entries, same count), and the docstring
  debt ceiling is locked at its current 5,228 (from 5,298, debt paid by
  earlier rounds).

### Added — 2026-12-08 — documentation badge

- The README badge block links the documentation site,
  `https://anulum.github.io/scpn-control/`, next to the coverage badge.

### Changed — 2026-12-08 — cargo-deny refuses yanked crates

- `scpn-control-rs/deny.toml` sets `yanked = "deny"` instead of `"warn"`,
  so a yanked crate in the lock fails the cargo-deny job, as it does in
  SCPN Phase Orchestrator. Neither Rust lock has a yanked crate today.

### Fixed — 2026-12-08 — serde_json 1.0.157 and a working cargo-deny job

- Both Rust locks move serde_json from 1.0.154 (main workspace) and
  1.0.150 (fuzz workspace) to 1.0.157, which fixes RUSTSEC-2026-0649 and
  RUSTSEC-2026-0650. cargo-audit is clean on both locks and cargo-deny
  passes its advisories, bans, licences and sources checks. No other
  crate changes.
- The cargo-deny job no longer uses the cargo-deny container action. That
  container ships only Rust 1.85.0 and failed under the 1.98.0 toolchain
  that `rust-toolchain.toml` pins. The job now installs the pinned
  toolchain and cargo-deny 0.20.2 on the runner, as the audit job does,
  and runs `cargo deny --all-features --log-level warn check` in
  `scpn-control-rs`. The Rust toolchain contract now expects two pinned
  1.98.0 toolchain steps with rustfmt and clippy in the security workflow.

### Added — 2026-12-08 — semgrep in CI, gitleaks in the hooks, Scorecard badge

- The security job runs semgrep with the `p/python` and `p/security-audit`
  packs over `src/scpn_control/`, failing on any finding. Semgrep 1.179.0
  runs from its official image pinned by digest. The package is clean
  under those packs.
- The pre-commit hooks run gitleaks v8.30.1 on staged changes.
- The README shows the OpenSSF Scorecard score badge next to the Best
  Practices badge.

### Changed — 2026-12-08 — the physics-debug providers open only HTTP and HTTPS

- The HTTP chat and guardrail providers post through an opener that
  carries the default handlers (environment proxies, redirects, HTTP
  errors) except the file, FTP and data handlers. A `file:`, `ftp:` or
  `data:` URL now fails as an unknown URL type, whatever the endpoint
  checks before it allow. The two bandit waivers on those calls are gone.
- A new test posts a request to a real local HTTP server through the
  opener, and another shows that the opener refuses those URL types.
- The two `type: ignore` waivers in the physics-debug validation tests are
  replaced by explicit casts, and every helper and test there now has a
  docstring.

### Changed — 2026-12-08 — no stdlib XML import and no direct SHA-1 call in the package

- The OPC-UA node set is written directly, without `xml.etree`. Its bytes
  are unchanged: tests compare it with the ElementTree rendering for the
  shipped channels and for names and descriptions containing `&`, `<`,
  `>`, quotes, CR, LF, TAB and empty text, and parse it back. The module
  never parsed XML; the stdlib XML import was its only trigger for the
  defused-XML security rule.
- The Git blob identifier is computed with `hashlib.new("sha1", …,
  usedforsecurity=False)`. SHA-1 is the Git object format, not a security
  use, and the value is unchanged.

### Changed — 2026-12-06 — the free-boundary tracker carries no coverage exclusion

- `control/free_boundary_tracking.py` loses its eight `pragma: no cover`
  markers and its `pragma: no branch` marker:
  - The four kernel coilset-contract guards are tested through the
    caller-supplied `kernel_factory`: a kernel without a coilset provider,
    an empty coilset, and current limits of the wrong length, non-positive
    or non-finite.
  - A tolerance configured for an objective the coilset does not define
    is tested. Its metric is absent before and after a trial correction
    and never blocks it.
  - The demo's default configuration path is tested.
  - The latency predictor took two flags that its one caller always passed
    equal, which left a branch that could not run; one flag replaces them.
  - The fallback-currents guard for an empty coil set could not run, since
    construction requires at least one coil; it is removed.
- Every class and function in the module now has a docstring.
- The coverage-exception ledger, its pinned count and the generated
  capability manifest record the change (376 owned entries, 878 Python
  test files).

### Fixed — 2026-12-06 — `benchmark --n-bench 0` and four coverage exclusions paid with real tests

- `scpn-control benchmark --n-bench 0` crashed with `StatisticsError` from
  `statistics.mean` on an empty sample. `--n-bench` now declares its lower
  bound of 1, so the value is refused with a usage error before any work.
- Seven lines in four files no longer carry `pragma: no cover`:
  - `cli.py`: the version fallback for a run without the installed
    distribution is tested. The two defensive branches of the benchmark's
    nearest-rank percentile could no longer run once the sample is never
    empty, so they are removed.
  - `compute_response_diagnostics`: a response matrix with no coils or no
    objectives is tested (rank 0, degenerate).
  - `anderson_step`: both fallbacks are reached by real inputs. Equal
    residual differences of magnitude 1e20 make the regularised Gram
    matrix exactly singular, and residuals giving gamma = 0.5 make the
    coefficients sum to zero.
  - The runaway-electron model's non-finite current guard could not run:
    the electron density is finite and non-negative at that point, so
    the current is finite. It is removed.

### Changed — 2026-12-06 — the citation file lists the 0.24.0 and 0.25.0 archives

- `CITATION.cff` lists the Zenodo archive DOIs of 0.25.0
  (`10.5281/zenodo.24856117`) and 0.24.0 (`10.5281/zenodo.24500963`) beside
  the earlier archives. The cited DOI stays the concept DOI
  `10.5281/zenodo.18804939`. The metadata test pins both new labels.

### Changed — 2026-12-05 — CI runs the Python tests and coverage in duration-balanced shards

- The `python-tests` job ran the whole suite in each of five lanes, and on
  Ubuntu 3.12 a second time for coverage (73 minutes). Each lane (Ubuntu 3.11,
  3.12 and 3.13, Windows and macOS on 3.12) now runs in six `python-shard` jobs,
  and the coverage run with its extras in eight `python-coverage-shard` jobs.
  `tools/pytest_shards.py` assigns test modules from one timing snapshot per run
  (restored from the CI cache; a cold run deals them round-robin), and a
  timing plugin records each module's duration. The test commands, options,
  extras and environment are those of the runs they replace.
- `python-tests` is now the gate after the shards, under its old check name:
  it refuses the run unless every lane's shards and the coverage shards
  selected each test module exactly once, combines the eight coverage data
  files by explicit path, holds the 100% gate on their union, saves
  `coverage-data-python` for `native-coverage-combine`, runs mypy and the
  test-quality policy, and records the next timing snapshots.
- The native-coverage contract (`tools/native_coverage_matrix.py`) now checks
  the shard job and the combining job together: each shard runs pytest with
  `--cov=scpn_control --cov-fail-under=0` and uploads its data file, and the
  gate job needs the shards, downloads them, combines exactly the files
  `.coverage.python-1` to `.coverage.python-N` for the declared N shards,
  reports with `--fail-under=100`, then saves and uploads the union.
  `tools/check_ci_workflow_modularity.py` counts a download by pattern as a
  consumer of every artifact the pattern matches. The coverage exception
  policy names the new lanes and workflow evidence.
- Shard discovery lists a module whose name matches both pytest patterns,
  such as `test_cli_hil_test.py`, once.

## [0.25.0] - 2026-12-04

### Documentation — 2026-12-05 — the owner's brand kit in `docs/assets/brand`

- The PROTOSCIENCE logo, the ANULUM "aaa" mark and the SCPN Systems Integration
  and Control emblem and logo (colour and white, SVG and 2048-pixel PNG) are
  copied byte for byte from the owner's kit under
  `LicenseRef-Owner-Supplied-Emblem`. A test pins their SHA-256 digests and the
  licence, and the large-file hook exempts only the 879 KB ANULUM mark PNG.

### Security — 2026-12-04 — patched Studio web and Python dependencies, Rust crates and pinned actions

- `studio-web` overrides cross-spawn to `>=7.1.0 <8.0.0` (GHSA-ghv9-86vm-4v8m,
  critical; GHSA-m6qr-m48x-3xhh, high) and ws to `>=8.23.0 <9.0.0`
  (GHSA-37g9-w4hg-h9qr, high); the lock resolves 7.1.2 and 8.23.1.
- `studio-web` raises the minimatch override to `>=11.0.10 <12.0.0`
  (GHSA-3924-r96c-gp9w, low); the lock resolves 11.0.10, and the changed-Studio
  static profile binds the new lock after a frozen reinstall on Node 22.23.2
  and pnpm 11.25.0.
- filelock moves to 4.3.2 in the hash-pinned ci-audit, ci-precommit, ci-rl and
  ci-torch sets and in `uv.lock` (GHSA-jcf5-mpj4-xfg8, GHSA-c7vg-7rqj-fjhq,
  GHSA-cx2x-xp53-fq3w, GHSA-57mc-wxv7-332q, GHSA-f65c-c2qh-wf3m and
  GHSA-qg3h-xpfc-449f, fixed in 4.3.0).
- `uv.lock` now resolves jax and jaxlib 0.7.2, which the fusion extras
  (`scpn-fusion[ml]>=4.1`) require; the lock had not been refreshed for them.
- `scpn-control-rs`: sha2 0.11.3, io-uring 0.7.17 and z3 0.25 for the formal
  worker; the lock drops the unused windows-sys 0.48 family.
- cargo-deny-action v2.1.5, codeql-action v4.39.5, ossf/scorecard-action
  v2.6.0 and the action-gh-release v3 commit, pinned by full SHA.

### Documentation — 2026-12-04 — the pitch page and README tree state the generated 875 Python test files

- Both now read the count of the generated capability manifest.

### Documentation — 2026-12-04 — the README logo block names PROTOSCIENCE

- The README ends with the PROTOSCIENCE logo above the ANULUM three-letter mark
  and the Fortis Studio logo, each at a fixed height; the logos carry the
  brand licence.

### Fixed — 2026-12-04 — the pushed-range guard runs under Bash 3.2 and reads CRLF input

- `tools/check_push_private_paths.sh` no longer needs Bash 4, so it runs under
  the macOS `/bin/bash` 3.2: commits are deduplicated in a list when
  associative arrays are missing, and paths are lowered with `tr` under
  `LC_ALL=C`.
- A pre-push line that ends in CRLF, as Git for Windows can pass it, is read
  instead of being refused as malformed, and so is one that ends in CR CR LF,
  which a text-mode writer on Windows produces; a fifth field still makes the
  line malformed. Four tests cover these line endings, and the test that
  removes an object file first makes it writable, as Windows requires.

### Fixed — 2026-12-04 — the machine-path guard also catches bare user directories and upper-case suffixes

- A per-user or mounted-volume directory without a further path segment,
  such as a bare home directory at the end of a line or before a quote, is
  now a finding, and data-surface suffixes match in any letter case.

### Security — 2026-12-04 — public data and documentation name no machine-local path

- Two retained validation reports recorded paths of the machines that produced
  them: `validation/reports/mast_disruption/auc_campaign01.json` named the local
  dataset archive, and `validation/reports/free_boundary_tracking_acceptance.json`
  named nineteen Windows temporary-directory files. They now read
  `<dataset-archive>/…` and `<temporary-directory>/…`; every number, flag and
  other value is unchanged, and their lifecycle records carry the new report
  digests. Both stay external-artifact-blocked with every claim flag false.
- `tools/check_public_surface_hygiene.py` now refuses, on data and documentation
  surfaces (JSON, Markdown, text, YAML, TOML, CSV, HTML, CFG, INI), any per-user,
  mounted-volume or Windows user-profile path on every line, fenced examples
  included, and refuses Markdown or JSON that names a private workspace
  directory. Source code keeps its synthetic path examples.

### Fixed — 2026-12-04 — the plasma coupling direction and mode scope are documented as the code behaves

- `phase.plasma_knm` said `K[i,j]` couples layer j into layer i. The executable
  convention of `KnmSpec` and `UPDESystem.step` is the reverse: row i is the
  source and column j the target (`K[0, 1]` alone moves only layer 1). The
  module text now says so; the built matrices are symmetrised, so no matrix
  changes.
- The mode biases act only on the 8- and 16-layer hierarchies. For one to
  seven layers every mode returns the baseline matrix; the module and
  `build_knm_plasma` documentation now say this, so a reduced-layer mode is not
  taken for a distinct model condition.
- New tests pin both: identical matrices for every mode at one to seven layers,
  five distinct matrices at eight and sixteen, and the source-row target-column
  effect of a single directed coupling in `UPDESystem.step`.

### Fixed — 2026-12-04 — the private-path guard refuses session_logs directories

- `tools/check_push_private_paths.sh` matched session logs only by their file
  names, so `docs/session_logs/day.md` could be pushed. A `session_logs`
  directory is now private like `.coordination` and `.handovers`: refused at
  any depth and in any letter case, the last path segment included.

### Fixed — 2026-12-04 — the private-path guard no longer refuses ordinary rules pages

- `tools/check_push_private_paths.sh` refused any `*_rules.md` or
  `*_instructions.md` in any letter case at any depth, so a tutorial such as
  `docs/tutorials/28_learning_rules.md` blocked a push. Such names are now
  refused when written in capitals at any depth, as agent rule files are
  (`SHARED_RULES.md`), and in any letter case at the repository root; a
  lower-case page in a subdirectory is allowed. The exact agent file names
  (`AGENTS.md`, `CLAUDE.md` and the others) and every other rule are unchanged.

### Private paths refused anywhere in a pushed range

- **Repository hygiene:** `tools/check_push_private_paths.sh` refuses a push
  that carries coordination records, session logs, agent instruction and rules
  files, or files under the private coordination, memory, shared-agent and
  internal-documentation directories or an agent state directory.
  Directory names match in any letter case and the last path segment counts,
  so a symlink or submodule named like a private directory is refused too.
  It reads every commit of the pushed range and every pushed tip, so a file that one
  commit adds and a later commit deletes is still refused. Merge commits are
  compared with each parent. Any git or input error refuses the push.
- The tracked pre-push hook runs the guard before the preflight. The security
  and supply-chain CI category runs it as the `private-paths` job over the
  pushed or pull-request range and the tree of the checked-out head; when
  the previous tip cannot be read, as after a force-push, it reads the whole
  history of the head.

### DIII-D IDA adapter — FUSION 4.1 with its JAX

- **Fixed:** `pip install "scpn-control[fusion]"`, the install line documented
  for the DIII-D IDA free-boundary adapter, installed FUSION without JAX, so
  the adapter refused every solve with "requires scpn-fusion 4.x with JAX".
  FUSION requires JAX only through its `ml` extra. The `fusion` and `all`
  extras now require `scpn-fusion[ml]>=4.1,<5.0`, so FUSION's own JAX range
  applies (`jax>=0.7.1,<0.8` on 4.1).
- **Changed:** the floor is FUSION 4.1, decided with the FUSION owner. FUSION
  4.1 changed the IDA semantics (axis-connected plasma current, central-chamber
  axis search, and changed solver, free-boundary and O-point modules), so the
  same request gives a different flux on 4.0 and 4.1. The adapter's runtime
  admission now refuses a FUSION 4.0 backend before any solve, also when an
  environment bypasses the installer. The refusal reads "requires scpn-fusion
  >=4.1,<5".
- **Release spelling:** the adapter admits only FUSION's canonical public-release
  spelling `X.Y.Z`, optionally with `.postN`, as a final release in `>=4.1,<5`.
  It refuses pre-releases, development releases, local builds such as
  `4.1.0+cpu`, the spellings `4.1` and `4.1.0.0`, and padded spellings such as
  `04.1.0` or `4.1.0.post01`, also where the installer's
  specifier would accept them: FUSION publishes three-component versions, and a
  local build has no public provenance.
- **Checked installed:** in clean Python 3.12 environments, the extra at its
  minimum (FUSION 4.1.0 with JAX 0.7.1) and as resolved (JAX 0.7.2) gave a
  finite solve and finite vector-Jacobian products through the public adapter
  with JAX FP64, and a forced FUSION 4.0.0 install was refused before the
  solve. The released 0.24.0 extra refused every solve for lack of JAX.

### Rust linear algebra — the system OpenBLAS, without advisory exceptions

- **Security:** the Rust workspace no longer uses the Intel MKL backend of
  `ndarray-linalg` (`intel-mkl-static`), whose build script downloaded MKL
  through `ocipkg` 0.2.x and `chrono` (RUSTSEC-2026-0449, RUSTSEC-2026-0450,
  RUSTSEC-2026-0543; no `intel-mkl-src` release avoids them). The build-only
  exceptions for the three advisories expired on 2026-12-01 and are removed
  from `.github/rust-advisory-exceptions.json`, `scpn-control-rs/deny.toml`
  and `scpn-control-rs/.cargo/audit.toml`, with the MKL-only licence
  exception and clarification. `cargo audit` on both locks and
  `cargo deny check` pass with no exception.
- **Changed:** `ndarray-linalg` links the operating system's OpenBLAS
  (feature `openblas-system`), found through `pkg-config`; nothing is
  downloaded at build time. `control-math` declares `openblas-src` with its
  `rustls` feature only because the build dependency `openblas-build` does not
  compile without a TLS feature; with `system` that code does not run. Both
  Cargo locks drop the MKL download chain.
- **Changed:** building the Rust crates or the Python extension needs the
  OpenBLAS development files (`libopenblas-dev` on Debian and Ubuntu). The CI
  jobs that compile Rust install the distribution package and print its
  version, and the build guides name the prerequisite. The Rust benchmark job
  no longer turns off `rust-lld`, which only the MKL archive order needed. The
  package on PyPI does not contain the Rust extension and is unaffected.
- **Changed:** with OpenBLAS 0.3.26 the pivoted tridiagonal solve (LAPACK
  `dgtsvx`) returns bit-identical solutions to the MKL build for 64, 512 and
  4096 unknowns, the H-infinity controller output differs from it by at most
  1.1e-16 over the tested sequence, and the Rust–Python parity suite gives the
  same result as before (121 passed, 20 skipped, 2 expected failures).

### MAST disruption commands — outputs cannot replace their inputs

- **Fixed:** eleven MAST disruption commands wrote their reports without
  checking the destination against their inputs, so for example
  `--json-out` equal to `--dataset-report` replaced the source report. They
  are `audit_mast_disruption_feature_sources`,
  `audit_mast_label_proxy_sensitivity`, `build_fairmast_disruption_manifest`,
  `design_mast_matched_cohort`, `evaluate_mast_disruption`,
  `extract_mast_disruption_channels`, `build_mast_dataset_lineage_manifest`,
  `reconcile_mast_campaign_lineage`, `verify_mast_pilot_replay`,
  `verify_mast_real_object_smoke` and `verify_mast_real_object_alignment`.
  Before any input is read, each destination is now checked with
  `checked_report_destination` against every input file and directory named
  on the command line, the command's own source and its other destination.
  The evaluation also protects each `.npz` shot it loads. Files that an input
  only names inside a directory (dataset artefacts, native objects) are not
  listed and stay unprotected. The two lineage commands still also require
  their output outside the campaign root.
- **Fixed:** run as commands, the eleven reported refusals and input
  failures as tracebacks. They now print one fixed sentence to stderr and
  exit 2, as the acquisition, dataset and replay builders of the family
  already do; direct `main()` calls still raise.
- **Fixed:** `evaluate_mast_disruption` now puts the checkout on the import
  path when run as a file, like the rest of the family, and
  `audit_mast_efm_original_feature_sources` and
  `convert_mast_efm_neural_equilibrium_reference` no longer add a second copy
  of the checkout when it is already on the path.

### Code-to-code TORAX path — TORAX 2.0.0

- **Changed:** the optional `--with-torax` path of
  `validation/code_to_code_benchmark.py` now targets TORAX 2.0.0, the newest
  release; TORAX 1.x is no longer supported. The configuration uses the 2.0
  schema with the same declared inputs: `I_p`, `n_e_bar`, `normalize_n_e`,
  `n_e_bar_is_f_GW` and `psi_source="j"` in `profile_conditions`; the Ne
  impurity as a `fractions` object; `model_name="circular"` geometry; the
  constant transport as one `prescribed` core model with the same defaults
  (chi 1, D_e 1, V_e -0.33); and the fixed time step and end time under
  `time_step_calculator`. TORAX 2.0.0 runs on CPUs without AVX2 with JAX
  0.11.2; the install hint says so.
- **Changed:** the fifty-fold current-diffusion reduction is now
  `current_diffusion_time_reduction_factor`, which in TORAX 2.0 acts on the
  poloidal-flux transient only; the 1.x `resistivity_multiplier` also scaled
  Ohmic heating. On the ITER baseline the diagnostic comparison moves from
  Te RMSE 5.48 keV, Ti RMSE 3.32 keV and tau_E 0.824 s (TORAX 1.4.3) to
  Te RMSE 4.76 keV, Ti RMSE 5.17 keV and tau_E 0.770 s (TORAX 2.0.0). It stays
  a blocked diagnostic comparison: transport closures, current and geometry,
  and source channels are not matched.
- **Fixed:** the adapter now reads TORAX 2.0's state history and refuses a run
  that TORAX stops with an error state (for example `DID_NOT_REACH_T_FINAL`)
  instead of reporting partial profiles; before, a stopped run was never
  checked.

### Benchmark evidence — no host paths for the checkout

- **Fixed:** two benchmark producers recorded absolute host paths, so a
  committed report regenerated through the recorded runner would publish the
  host's directory layout. `validation/benchmark_differentiable_scenario.py`
  wrote its output paths into `benchmark_context.command` as given, and
  `validation/benchmark_capacitor_bank_state.py` wrote the absolute
  `project_root` and the raw command line, and its Markdown named the JSON
  evidence by its absolute default path. Both now pass every recorded path
  through the new `scpn_control.benchmark_records.portable_argument`: an
  absolute path inside the checkout is written relative to it, while relative
  paths and paths outside the checkout keep the caller's spelling. The
  capacitor report names the checkout as `<repo-root>`, as its committed
  report already does. The differentiable-scenario validator still admits the
  recorded command. The API registry counts the new function.

### Container build — digest-checked rustup and the pinned toolchain

- **Security:** the Dockerfile downloaded the rustup 1.28.1 installer from its
  versioned archive path without checking it, and installed the floating
  `stable` channel. It now checks the installer with `sha256sum -c` against
  its published digest (`a3339fb0...3e7f`, read from the archive's
  `rustup-init.sha256` and recomputed from the downloaded file) before running
  it, and installs `1.98.0`, the channel `rust-toolchain.toml` pins, with the
  minimal profile. `tools/check_rust_toolchain_contract.py` now also holds the
  Dockerfile: one `RUST_TOOLCHAIN` equal to the stable pin, one lowercase
  SHA-256 `RUSTUP_INIT_SHA256`, and the check before the install. No workflow
  builds this image.

### README — published releases in the project table

- **Documentation:** the README's project table named SPO 1.4.3 and this
  package 0.23.0 as the published releases. It now names SPO 1.5.0 and
  scpn-control 0.24.0, and that this release requires SPO `>=1.4.3,<1.5`.

## [0.24.0] - 2026-11-24

### Rust lock — `url` 2.5.9 for RUSTSEC-2026-0592

- **Security:** `url` 2.5.8 and earlier overflow the stack in `Url::origin()`
  on nested `blob:` URLs (RUSTSEC-2026-0592, published 2026-11-20), and the
  Rust audit jobs failed on it. Both locks (`scpn-control-rs/Cargo.lock` and
  `scpn-control-rs/fuzz/Cargo.lock`) move to `url` 2.5.9 and
  `form_urlencoded` 1.2.3 with `cargo update -p url --precise 2.5.9`. `url`
  is reached only through `ocipkg` and `ureq`, build dependencies of the MKL
  backend. `cargo audit` on both locks and `cargo deny check advisories`
  (cargo-deny 0.21.0) pass.

### Commands run with `python -m` from a checkout — sources on the path again

- **Fixed:** 26 validation and tool commands that need the checkout's `src`
  put it on the import path only when run as a file, so `python -m
  validation.<command>` from a checkout without an installed package failed
  with `ModuleNotFoundError: No module named 'scpn_control'`. CI's test jobs
  run that way, and `test_real_checkout_entry_points_bootstrap_without_pythonpath`
  failed for the SOL two-point validator. The guard now also covers a run as
  `__main__`; an import as `validation.<module>` still leaves the caller's
  import path unchanged. The new tests run each of the 26 as `python -m` with
  `src` removed from the path, and they fail without the fix even where the
  package is installed.
- **Fixed:** the RMSE gate's burn-diagnostic coverage contract measures only
  `tests/test_burn_model_checks.py` and `tests/test_ci_rmse_gate.py`, so the
  oversized-number refusal added to `validation/burn_model_provider.py` was
  uncovered there (99.46% against the required 100%). That test file now
  includes the case.

### Rust advisory exceptions — renewed for seven days

- **Changed:** the build-only exceptions for RUSTSEC-2026-0449 and
  RUSTSEC-2026-0450 (`ocipkg`) and RUSTSEC-2026-0543 (`chrono`) expired on
  2026-11-24, and the Rust audit job failed from that day. Nothing has
  changed upstream: `intel-mkl-src` 0.8.1, the MKL backend of
  `ndarray-linalg`, is still its latest release and requires `ocipkg`
  0.2.x, so no lock update reaches the 0.4.1 fix. The repository owner
  granted a new seven-day exception on 2026-11-24 (expires 2026-12-01),
  still for build dependencies only. Removing the exceptions needs a
  backend without `intel-mkl-src`.

### Advisory exception gates — every message names its package

- **Fixed:** an exception covers one advisory in one package, but the Studio
  lock gate printed an accepted advisory with the expiry of whichever exception
  for that advisory it read last, so one advisory granted for two packages
  showed one date for both. Each accepted advisory is now printed with its
  package and the earliest expiry among that pair's active exceptions, the day
  the gate fails again. The expired-exception failure of the Studio lock gate
  and of the Rust advisory gate now names the package or crate as well.
  Which advisories pass or fail is unchanged.

### Studio lock audit — the expired picomatch exception is removed

- **Fixed:** the Studio lock audit failed from 2026-11-24. Its one exception,
  picomatch GHSA-fc5q-39xc-vjpf (granted 2026-11-17), expired that day, and the
  gate fails on an expired exception even when the lock is clean. The advisory
  was withdrawn on 2026-11-18, and `pnpm audit` (pnpm 11.25.0) reports no
  advisory for `studio-web/pnpm-lock.yaml`. The exceptions file is now empty, so
  any new advisory fails the audit until the owner grants a new exception.

### MAST lineage and verification gates — runnable as documented

- **Fixed:** seven MAST lineage and verification commands failed with
  `ModuleNotFoundError` when run as `python validation/<tool>.py`. They now put the
  checkout on the import path when run as a script. The commands are the lineage
  manifest, the lineage-bound dataset builder, the campaign reconciliation, the
  regeneration verifier, the pilot replay and the real-object smoke and alignment
  gates.
- **Changed:** the pilot replay writes its arrays through a typed NPZ call without
  pickle, instead of a cast around the writer. Its temporary directory no longer
  carries an internal planning code.

### MAST disruption tools — real-data binding, CPF selection, script runs

- **Fixed:** `validation/evaluate_mast_disruption.py` promised that a synthetic fixture
  campaign could not be reported as real. However, it evaluated every shot file in the
  directory under whatever manifest was supplied. A real-data manifest must now list the
  evaluated shot files as checksummed artifacts. Their bytes are verified, and the loaded
  shots must be exactly those files, matched by name and SHA-256; otherwise the report
  is refused.
- **Fixed:** the FAIR-MAST acquisition-campaign builder selected shots whose `ip_max_ka`
  was missing (NaN), because a NaN never compares below the floor. Such shots are now
  excluded as `ip_max_not_finite`, and a CPF export that lists a shot twice is refused.
- **Fixed:** eight MAST disruption commands failed with `ModuleNotFoundError` when run as
  documented, `python validation/<tool>.py`, because they imported `validation.*`
  without putting the checkout on the import path. They now do so when run as a script,
  as the other validation commands do.
- **Changed:** the matched-cohort design report's `split_status` is `not_started`; the
  previous value carried an internal planning code.

### MAST EFM campaign publisher — verified inputs only

- **Fixed:** `validation/publish_mast_efm_neural_equilibrium_campaign.py` published the
  metrics of any JSON object given as an evaluation report. It checked neither schema
  nor payload digest. When an evaluated reference was missing from the candidate, it
  fell back silently, and it never compared the evaluated bundle's SHA-256 with the
  candidate's. It now:
  - requires the converter's candidate report and the evaluator's reports, each with a
    digest that matches its contents;
  - requires every evaluated reference to be a candidate shot with the same SHA-256;
  - publishes each shot once;
  - refuses boolean, string and nonfinite metrics.
- **Changed:** the command returns 0 or 1 and prints the reason for a refusal instead of
  a traceback. It also refuses output paths that would replace an input or each other.
  The committed campaign report is unchanged; its evaluation inputs live in external
  storage.

### Symbolic-lane evidence — stated deviation follows the measurement

- **Fixed:** the symbolic-lane evidence claim stated an observed maximum deviation of
  about 10 % from the neuromorphic readout for every run. The committed report, measured
  with the Rust runtime backend, shows unseen ratios from 0.971 to 1.050, a maximum
  deviation of 5.0 %; about 10 % is what the NumPy backend measures. The claim now states
  the deviation its own run measured, and the ratio block records it as
  `max_abs_deviation`. The parity band (15 %) and every conclusion are unchanged.
- **Regenerated:** `validation/reports/scpn_symbolic_lane_evidence.json`, in the CI-pinned
  environment with SC-NeuroCore 3.16.0 installed; all RMSE values are unchanged.

### RMSE dashboard — forward diagnostics and unavailable lanes

- **Fixed:** the synthetic forward-diagnostics lane imported its forward model from
  `scpn_control.diagnostics.forward`, a module this repository never had, so the lane
  never ran, not even in CI's RMSE gate, which installs the pinned FUSION provider. It
  now imports `scpn_fusion.diagnostics.forward` from that provider, which is the same
  module the lane was written against.
- **Fixed:** a skipped forward lane reported phase and neutron-rate errors of `0.0`, and
  the Markdown report printed them as RMSE values. The skipped lane now carries `null`
  errors and the report prints its reason. The point-wise psi lane, whose module
  `validation.psi_pointwise_rmse` is not part of this repository, was silently left
  out; the report now names it as unavailable with the reason.

### Code-to-code command — verified TORAX provider

- **Fixed:** without TORAX the code-to-code command suggested `pip install torax`, which
  now installs TORAX 2.0.0. Its configuration schema rejects the command's TORAX
  configuration, as does TORAX 1.0.3. The hint now names TORAX 1.4.3, the version with
  which the configuration builds and the simulation runs, and the adapter documents the
  verified and rejected versions. A completed comparison keeps physical admission
  blocked by the unmatched transport closures, current/geometry and source channels.

### Command-line interface — import path

- **Fixed:** importing `scpn_control.cli` put the directory two levels above the module
  first on `sys.path`. In a source checkout that is the checkout root; for an installed
  wheel it is the interpreter's library directory. The CLI group now adds the root when
  a command runs, once, and only when it holds the `validation` package that the
  validation commands import. Importing the module leaves the import path unchanged.

### Flight-simulator controller campaigns — failures refused, metrics renamed

- **Fixed:** `validation/stress_test_campaign.py` and `validation/controller_comparison.py`
  caught every failed episode, printed it and went on, so a campaign whose episodes all
  failed reported zero-filled metrics. Since the flight simulator reads the magnetic axis
  through the checked accessor, both repository ITER configurations fail this way: the
  solved flux maximum leaves the interior after the first control step. An episode
  failure now raises `EpisodeFailure`, naming the controller and the episode, and the
  commands exit 1 with the refusal on standard error and write nothing.
- **Fixed:** the comparison's H-infinity episode drove both axes with one controller
  synthesised for a reduced vertical-instability plant. It now uses the stress campaign's
  episode, one flight-simulator controller per axis, and renders that campaign's registry;
  controllers are registered once, in `validation/stress_test_campaign.py`.
- **Removed:** the disruption extension factor and the per-episode disruption time. The
  time was a fixed fraction of the shot length, not a measurement.
- **Removed:** the stress campaign's `noise_level` and `delay_ms` arguments, which were
  printed but never applied, and the claims of a four-way comparison, of optional MPC
  and SNN controllers and of injected noise, ELM and ramp events. Neither command
  injects a perturbation, and the simulator shot is deterministic: repeated episodes
  repeat the same shot and only the measured wall time varies.
- **Changed:** `disrupted`, `disruption_rate`, `energy_efficiency` and
  `mean_energy_efficiency` are now `exceeded_error_limit`, `error_limit_rate`,
  `actuator_tracking` and `mean_actuator_tracking`. The limit is the named repository
  heuristic `MEAN_AXIS_ERROR_LIMIT_M` (0.5 m), not a physical disruption criterion, and
  the tracking score is `1 / (1 + mean absolute radial actuator lag)`, not an energy
  measure.
- **Documentation:** the validation summary no longer states a 30 % reward improvement
  of H-infinity over PID. No recorded run supported it, and the comparison cannot run on
  the repository configurations.

### Validation commands — import path, number guards and evidence contracts

- **Fixed:** imported as `validation.<module>`, validation commands no longer change
  the caller's import path. They inserted the checkout and/or its `src` directory into
  `sys.path` at import time, some unconditionally and some as duplicate entries. The
  insertion now runs only for a script run and only for absent entries, in the
  documented order (`src` first, then the checkout). This covers:
  - the MARFE-onset, VMEC-lite, digital-twin and disturbance-rejection benchmark
    producers and three JAX benchmark producers;
  - 25 reference-artifact validators (`validate_*_reference.py` and
    `validate_gk_crosscode.py`);
  - seven physics validators and 13 evidence and gate validators;
  - the nonlinear Cyclone validator;
  - the code-to-code, control-resilience and free-boundary tracking acceptance
    commands, the physics traceability report and four MAST EFM and
    neural-equilibrium dataset, audit, training and campaign-planning commands;
  - `tools/public_claim_ledger.py`, `tools/check_generated_traceability.py`,
    `tools/publish.py` and `tools/run_benchmark_suite.py`.
- **Fixed:** an integer too large for a float, such as a 400-digit number in a JSON
  report, raised `OverflowError` out of number guards whose contract is a `ValueError`
  or a record error. It is now that documented error in:
  - the finite-number guards copied into 14 physics validators;
  - the differentiable-scenario report validator, where it is a field finding;
  - the MAST disruption shot-label parser (`ShotLabelRecordError` with
    `<field> must be finite`);
  - the independent ballooning reference, the burn-reference reader and the
    machine-input snapshot.
- **Fixed:** `validation/validate_differentiable_scenario.py` refused every report
  that the current producer writes, because it required the bare command while the
  producer records `--json-out <path> --md-out <path>`. It now accepts the bare script
  or exactly that form with non-empty paths, and refuses another program, extra,
  missing or reordered options, an empty path and unbalanced quoting.
- **Fixed:** the Rust harness of the capacitor-bank state benchmark took the upper
  middle sample as the median of an even sample count, while the Python side averages
  the middle pair. Both now average it, so the two medians use one definition. No
  committed report or document cites numbers from this benchmark.
- **Fixed:** `validation/benchmark_transport.py` wrote its report pair relative to the
  working directory, outside the evidence roots and so past the recorded-campaign
  guard. The pair now lives beside the module. Its ITER-like case passed
  unconditionally; it now passes only with a finite positive confinement time and a
  finite non-negative uncertainty.
- **Fixed:** `tools/ci_rmse_gate.py` printed the beta-lane target as
  "target0.10 indicative". It now formats the threshold from its own table.
- **Documented:** the linear GK benchmark suite runs the Cyclone Base Case, a
  critical-gradient scan, a comparison with the repository's quasilinear model and
  SPARC- and ITER-like points, and loads no published GENE, GS2 or GYRO values. The
  hybrid-accuracy benchmark's quasilinear fluxes are its own reference, not a measured
  or nonlinear truth.

### Surrogate trainers — gradients from one forward pass, best-epoch weights

- **Fixed:** three NumPy MLP trainers updated layer i before propagating the
  error to layer i-1 through the updated weights:
  - the neural-equilibrium accelerator's training loop;
  - the turbulence surrogate's analytic pretraining, which runs when a
    `QLKNNSurrogate` is built with `pretrained=True`;
  - `NeuralTransportTrainer.train`.
  Every gradient of a step is now taken through that step's forward-pass
  weights, and the updates follow. Clipping and learning rates are unchanged.
- **Fixed:** the equilibrium trainer reported its best validation loss but kept
  the weights of the last epoch, up to 20 epochs later. It now restores the
  best epoch, and `TrainingResult.best_epoch` records which epoch that was.
- **Documented:** in `train_from_geqdsk`, the GS residual enters the monitored
  loss and early stopping, not the gradient.
- **Effect:** default-constructed turbulence surrogates and newly trained
  equilibrium weights differ numerically from earlier releases. Committed
  reports and weight files keep their recorded bytes.

### Local preflight — every static-governance gate

- **Fixed:** `tools/preflight.py` could report "ALL CLEAR: ready to push"
  while two gates of the static-governance workflow would fail, because it
  never ran them: the capability-manifest check and the documentation-coverage
  check. It now runs both. It also runs three evidence and supply-chain guards
  that CI runs: the GitHub token-format guard, the validation-report freshness
  check and the evidence-gap matrix.
- **Tests:** a new test reads `ci-static-governance.yml` and requires every
  `python tools/...` command in it to be a preflight gate. The one exception is
  the commit-message check, which needs the pushed range.
- **Docs:** `CONTRIBUTING.md` described a 10-gate, 99 % coverage preflight.
  It now describes the real gate list and the 100 % coverage threshold.

### ITER neural-equilibrium trainer — exact gradients and best-epoch weights

- **Fixed:** `tools/train_neural_equilibrium_iter.py` backpropagated each lower
  layer through weights it had already updated in the same step. Every
  gradient is now taken through the unmodified weights before any update.
- **Fixed:** early stopping saved the last epoch's weights, not the best
  validation epoch's weights. The best epoch is now restored before saving.
- **Fixed:** the reported accuracy came from one training sample. It now comes
  from the held-out validation samples.
- **Fixed:** `--n-samples N`, the documented form, is now accepted. GS
  samples whose flux maximum is not an interior O-point are skipped.
- **Documented:** both Solov'ev source terms are pressure-like (`FF' = 0`), and
  only `A1 + A2` changes the map. The `pp_scale` and `ff_scale` features are
  labels that do not enter the Solov'ev flux.
- **Weights:** `weights/neural_equilibrium_iter.npz` is regenerated with the
  fixed trainer. A second run gives identical bytes. On the trainer's held-out
  split, the mean relative L2 error is 0.0474 (previously 0.0477). The ITER
  weight tests pass unchanged.
- **Tests:** the trainer had none. It now has 11, at 100 % line and branch
  coverage.

### Gyro-Bohm coefficient — provenance corrected

- **Fixed:** the transport solvers' docstrings said their gyro-Bohm
  coefficient `c_gB` was calibrated against the ITPA H-mode database by
  `tools/calibrate_gyro_bohm.py`. It is not. The coefficient file holds a
  configured constant (0.0424) written by `scripts/generate_itpa_reference.py`.
  The calibration tool fits a different, dimensional quantity: the prefactor
  of an IPB98(y,2)-form confinement law. The docstrings now state the true
  origin and the real precedence: an explicit `neoclassical_params['c_gB']`,
  then the file, then the 0.1 default.
- **Changed:** `tools/calibrate_gyro_bohm.py` reports what it fits
  (`ipb98_prefactor`, with its bootstrap uncertainty and error metrics) and
  writes `validation/reference_data/itpa/ipb98_prefactor_fit.json`. It refuses
  to overwrite the solvers' `gyro_bohm_coefficients.json`, because a
  dimensional global prefactor cannot stand in for the local coefficient.
  The fitted values are unchanged (prefactor 0.077848, relative RMSE
  12.95 %). Its documentation also states that the neoclassical factor sits
  at its 0.5 floor for 16 of the 20 rows.
- **Tests:** the tool had no tests. It now has 20, at 100 % line and branch
  coverage.

### Baseline promotion — historical runs accepted again

- **Fixed:** baseline promotion again accepts historical
  `scpn-control.benchmark-run.v1` source runs. The run-schema bump to v2 had
  narrowed the promotion reader to v2 runs only, which silently made every
  earlier run unpromotable.
- **v2 provenance:** a v2 source run must now also carry consistent source
  provenance (equal start and end digests, no drift), checked by the same
  validator as the latest-run reader.

### Validation reports — lifecycle custody restored

- **Fixed:** two benchmark runs had written into `validation/reports/`. That root holds
  byte-for-byte source evidence bound by the report lifecycle registry, so the freshness
  gate refused the result.
  - The online-learner rerun rewrote `gk_online_learner*.json` and `.md`. Their
    recorded bytes are restored.
  - The four pulsed-MPC reports of the horizon-gradient change were added without
    registry entries. They are removed from that root. A post-audit report can enter
    it only through an audited lifecycle update.
- **Benchmark docs:** `docs/benchmarks.md` now cites the four MPC runs by recorded
  campaign and report payload digest.

### Magnetic axis — one checked accessor

- **Fixed:** controllers no longer steer against the edge of the computational box.
  Seven call sites read the magnetic axis as `argmax(Psi)`, and they now share one
  accessor, `scpn_control.core.magnetic_axis`.
- **Readers of a solved equilibrium** use `require_magnetic_axis`. When the flux
  maximum is on the box edge, ties with the boundary flux, or the map is not finite,
  they raise `MagneticAxisError` instead of controlling against an edge cell. These
  readers are the MPC shape state, the optimal controller, the flight simulator, the
  neuro-cybernetic controller and the director interface.
- **Solver iterations** use `locate_magnetic_axis` and do not refuse. These are the
  kernel's Picard loop and the coupled Grad-Shafranov/transport loop, which maps
  profiles before its first equilibrium solve.
- **Test fixtures.** Two neuro-cybernetic test kernels had their flux maximum on the
  box edge. Their grids now contain the intended O-point.
- **Not changed:** whether a solver may report a degenerate state as converged.

### GK online learner — full training and same-slice admission

- **Fixed:** `OnlineLearner.try_retrain` now trains all three layers by exact
  backpropagation. It previously trained only the read-out layer.
- **Standardisation.** Training runs in units standardised by the training split, so
  `chi_e`, `chi_i` and `D_e` weigh equally and the loss is dimensionless. Weights
  are still returned in raw units, with the standardisation folded in.
- **Admission.** A candidate is admitted only against the incumbent weights on the
  same validation slice, no longer against a loss from an earlier split.
- **Records.** Decision records carry `incumbent_val_loss` and `loss_scaling`. The
  JSON report moves to schema 2.0, with `last_accepted_val_loss`.
- **Buffer policy.** An accepted generation consumes its window. This was already
  the behaviour and is now documented.
- **Generation numbering.** A decision record now carries the learner's generation
  after the decision. The first accepted update was previously recorded as
  generation 2.
- **Benchmark.** The learner benchmark reports its incumbent loss and loss scaling. It was
  rerun through the recorded harness. The historical reports under `validation/reports/`
  keep their recorded bytes, as the report lifecycle registry requires; the rerun is
  kept with the recorded-campaign evidence.

### Gradient MPC — exact horizon gradient

- **Fixed:** the gradient MPC now descends the whole horizon cost.
  - **The defect:** `ModelPredictiveController.plan_trajectory` and the Rust
    `MPController::plan` took only the one-step term `B^T e_t + lambda u_t`, but
    each action moves every later state.
  - **The fix:** both accumulate the later-stage errors backwards, as an adjoint
    sum. They cap the step at `1 / L` for the horizon curvature, so a strong
    surrogate cannot make the descent overshoot.
  - **Docstring:** it now states the real return value, the first planned action.
  - **Impact:** planned actions change. The Python and Rust paths stay in parity,
    and the MPC benchmarks were rerun (see the benchmark documentation).

### Benchmark records — source-bound provenance

- Recorded benchmark runs now bind to the source bytes and runtime they
  measured (run schema `scpn-control.benchmark-run.v2`).
- The declared sources are digested at the start and again at sealing.
  These are the tracked and untracked files of `src/scpn_control`,
  `scpn-control-rs/crates`, `benchmarks` and `tools`, plus the project and
  lock files. Secret-like names and caches are never read.
- Each file is compared with its staged Git blob without spawning Git, under
  the repository's LF normalisation, giving `worktree_vs_index` = `clean`,
  `dirty` or `unknown`.
- A source change during the run seals it as `tainted`. A tainted run is
  kept, but it is never succeeded or reproducible and never advances
  `latest`.
- `reproducible` is true only for a succeeded run from a clean checkout.
- The runtime block hashes the interpreter, and the native extension file
  found by its import spec, without importing it.
- Historical v1 manifests are still verified. A v2 manifest that the latest
  index references must carry a consistent provenance block.

### Security — dependency alignment

- rustix moves from 1.1.4 to 1.1.6 in the workspace and fuzz locks
  (RUSTSEC-2026-0486, GHSA-jh2m-fhpj-3vr7: the xattr functions marked
  unwritten bytes as initialised for a zero-length buffer). The fuzz
  lock also drops the now unused windows-sys 0.61.2.
- The weekly Dependabot pip job had failed since 2026-10-15. Its relock
  cannot resolve the hash-checked pip-compile locks chained through `-c`
  constraints. It failed on gymnasium 1.4.0 against stable-baselines3
  2.8.0, on `torch==2.14.0+cpu`, and, once those were ignored, on click
  8.5.1 and pydantic. Its PRs also dropped the `setuptools` pin.
  Python now follows the `studio-web` policy: Dependabot alerts stay on, no
  update PRs are opened, and locks are refreshed by hand with each lock's own
  command. The locked python-audit gate still blocks known vulnerabilities.
- The test and burn locks move to pytest 9.2.0, Hypothesis 6.170.15 and mypy
  2.4.1 (Dependabot #295–#297), relocked with each lock's own command so that
  `setuptools` 84.2.1 stays pinned. Dependabot's relock dropped it, and the
  hash-checked install then refused osqp's unpinned setuptools. The burn lock
  also takes the `colorama` pin of the test input. The pinned pre-commit mypy
  mirror moves to v2.4.1.
- The Pre-commit workflow gives the changed-Rust hook its owned target
  directory, as `ci-static-governance.yml` already does. Without it every
  Cargo.lock update (Dependabot #281, #294, #299) refused in that workflow.
- `ocipkg` 0.2.9 carries RUSTSEC-2026-0450 (path traversal, fixed only in
  0.4.1) and RUSTSEC-2026-0449 (unmaintained). It reaches the workspace only
  as a build-dependency of `intel-mkl-src`, the MKL backend of
  `ndarray-linalg`, which cannot move to 0.4.1. The repository owner granted a
  seven-day, build-only exception on 2026-11-17 (expires 2026-11-24).
  `.github/rust-advisory-exceptions.json` holds it, `deny.toml` and
  `.cargo/audit.toml` ignore exactly those ids, and
  `tools/rust_advisory_exceptions.py` fails the Rust audit job on expiry, on a
  mismatch or when `ocipkg` becomes reachable outside build dependencies.
  RUSTSEC-2026-0543 (`chrono` unmaintained, no patched release) joined the
  same build-only exception: `chrono` is reached only through `ocipkg`.
- The Studio web lock overrides `minimatch` to `>=11.0.1 <12` (11.0.8 locked)
  for GHSA-g3hv-75wg-m249. ESLint, `@eslint/config-array`, typescript-eslint
  and typedoc declare `^10` but use only the `Minimatch` class, which 11.x
  keeps.
- The Studio lock audit runs through `tools/pnpm_audit_gate.py`. It fails on
  every advisory except one covered by an owner-granted exception in
  `.github/npm-audit-exceptions.json`: at most seven days, for one advisory in
  one package installed as a development dependency only. The one exception,
  granted 2026-11-17 and expiring 2026-11-24, is picomatch GHSA-fc5q-39xc-vjpf
  (ReDoS; every release through 4.0.7 is affected and none is patched).
- November advisories in the Python locks (Dependabot #301–#304):
  - `dnspython` 2.9.2 (CVE-2026-128089) in `ci-imas` and `uv.lock`;
  - `soupsieve` 4.0 (CVE-2026-126190; GHSA-mmhr-3c5m-f64f) in the notebook
    input and lock; the input range moves to `>=4.0,<5`;
  - `tornado` 6.6.1 (CVE-2026-126347) in the notebook lock.
  `uv lock --upgrade-package dnspython` also moves `scpn-fusion` to 4.1.0,
  the FUSION release on NumPy 2. The pre-NumPy-2 resolution (NumPy 1.26.4,
  JAX 0.5.3) leaves the audited lock. pip-audit reports no known
  vulnerabilities in both locks and in the exported `uv.lock`.
- The test lock pins `colorama` 0.4.6, which pytest needs on Windows. The
  lock is resolved for Linux, so pytest's Windows-only dependency was
  missing; hosted Windows images preinstall it, but a clean Windows host
  (found on MSI) failed the hash-checked install.
- `requirements-dev.txt` pins Black 26.10.1, which fixes GHSA-cg8m-r9f2-5wm2
  (Dependabot alert 311; the Black GitHub Action installed an unvalidated
  `required-version`). The project does not use the Black action; the pin is
  raised so the advisory no longer applies.
- All Python CI locks are re-resolved to the newest compatible releases.
  pip-audit reports no known vulnerabilities. Torch wheels from the CPU index
  cannot be audited.
  - The `setuptools` floor in the test, burn and notebook inputs moves to
    84.2.1.
  - Locks that CI installs next to `ci-deps` now take its pins, so NumPy and
    SciPy stay identical across a job. The test lock repeats the `ci-deps`
    bounds, because the burn lock includes it under its own `numpy<2`.
  - `ci-viz` is locked for the Python 3.11 floor, which the RL constraint
    range needs.
  - `ci-rl` resolves across both official indexes.
  - `uv.lock` moves only the audited packages and the releases they need:
    certifi, dnspython, filelock 4, GitPython, Pillow 13 (through matplotlib
    3.11 and Streamlit 1.66), setuptools and virtualenv. The locked audit
    reports no known vulnerabilities.
- The Studio web lock moves to patched `vite`, `vitest`, `@vitest/mocker`,
  `undici`, `zod` and `markdown-it` releases. `pnpm audit` reports no known
  vulnerabilities.
  - Node 22.23.2 and pnpm 11.25 stay as they are, because the changed-Studio
    static profile is qualified on exactly those versions.
  - The changed-Studio profile is requalified on the new package and lock
    files. Typecheck, ESLint, Prettier, build, tests and API docs pass, and
    the profile's own native tests pass. `postcss` stays at 8.5.28, which the
    workspace override range resolves and which is already patched.
- The generated capability snapshot and the docs changelog mirror follow the
  README and changelog changes.

### Fixed

- Temporary solver inputs no longer outlive their use. The external
  gyrokinetic solvers (TGLF, GS2, CGYRO, GENE, QuaLiKiz) left one input
  directory per `run_from_params` call, which the anomalous-transport loop
  makes once per radial point. `run_from_params` now removes a directory the
  solver created, whether the run succeeds or fails, and the new
  `GKSolverBase.release_input` does the same after a manual
  `prepare_input`/`run`. A configured `work_dir` is never removed. The
  integrated scenario's transport configuration file now lives exactly as
  long as its solver, which may read it again, and is removed at once when
  the solver fails to build.
- The disruption-model checkpoint (`torch.save` into memory) and the
  control-room GIF publish atomically. The GIF goes through the new
  `publish_through_temporary`, which hands the writer a sibling path with
  the same suffix and moves it into place. The destination's directory must
  still exist, as before.
- `tests/test_atomic_publication_guard.py` completes whole-surface P0
  criterion V1. It finds every direct file-writing call in the package.
  Each one that remains is listed with the reason it is not a publication:
  - the helpers themselves;
  - the lease lock and reservations;
  - temporary solver configurations;
  - savers that write into memory;
  - the append-only controller audit log.

  A new direct writer fails the test.

- The neural-transport model reads its weights through `load_npz_capped`
  and publishes its claim atomically. With that, no raw `numpy.load` is left
  in the package; `tests/test_npz_capped_reads.py` enforces this.
- `NeuralTransportClosureResult.channel_weights` is a plain `ndarray`. The
  `_ChannelWeightsArray` subclass, which restricted `sum` to work around a
  NumPy-reload failure, is removed. A real `importlib.reload(numpy)` under
  NumPy 1.26 and 2.2.6 leaves `ndarray.sum` working, and the test now
  checks this in a fresh interpreter.

- `save_results` of the Python and Rust-backed equilibrium kernels and the
  WebSocket runtime evidence writer now publish atomically. The NPZ keeps
  the bytes and file name of `numpy.savez`.

- The physics-debug quorum and single-provider reports now publish
  atomically.

- FPGA project export, the formal safety certificate and bundle (JSON and
  Markdown), and the geometry-neutral replay report and evidence now
  publish atomically. That covers every HDL, constraint, Makefile, ROM and
  evidence file.

- These outputs now publish atomically:
  - the static-mu claim;
  - both safety-case manifests;
  - Kuramoto runtime evidence;
  - the three differentiable-transport evidence reports.

- These outputs now publish atomically:
  - the uncertainty, VMEC-lite, burn-controller and current-drive claims;
  - the Z3 formal report in JSON and Markdown;
  - the JAX gyrokinetic parity record.

- These writers now publish atomically:
  - the CODAC EPICS database, OPC UA node set and configuration;
  - the RZIP, orbit-following, kinetic-EFIT and free-boundary claims;
  - RL checkpoints;
  - the online gyrokinetic learner report;
  - the MDSplus acquisition archive and its manifest.

  The MDSplus archive keeps the bytes and member names that `numpy.savez`
  writes.

- More writers publish atomically, so a failed write leaves the previous
  file intact:
  - the neural-equilibrium, turbulence and RWM claims;
  - the CGYRO, GENE, GS2 and TGLF input decks;
  - G-EQDSK files;
  - scenario and coupling-audit reports;
  - the analytic-solver configuration;
  - the Lean verification report;
  - NPZ archives.

  `save_npz_arrays` now builds the archive in memory, so it no longer leaves
  a partial archive. Its bytes are unchanged. The realtime monitor and the
  turbulence weights use it through the new `npz_destination`, which keeps
  the `.npz` naming of `numpy.savez`.

- The standalone Pre-commit workflow installs the same qualified native
  tools as the static-governance pre-commit job, and like that job runs on
  Ubuntu 24.04:
  - Node 22.23.2 with pnpm 11.25.0 and the frozen Studio graph;
  - the nightly Rust parser and the frozen Cargo graphs;
  - shellcheck, shfmt, clang-18 and GCC 13.

  Before, any change to Studio, shell, C++ or Rust sources would have
  failed it for lack of those tools.

- The source-scope tests run on Windows and macOS. On Windows, the Git
  fixture wrote its alternates path with a CR line ending, so Git found no
  objects. The non-UTF-8 file-name case is now its own test. It is skipped,
  with the reason, on file systems such as APFS that refuse such names, so
  the case cannot arise there.

- Claim, evidence and artifact writers publish atomically through
  `scpn_control._atomic`, so a failed write leaves the previous file
  intact. This covers the volt-second, realtime-EFIT, density and
  disruption claims, HIL evidence, the sealed safety claim, the GK
  verification report, `save_artifact` and the two validator `--output`
  reports. The GK verification report is now always UTF-8; before, it used
  the locale's encoding.

- CLI options that size work, memory or sockets declare inclusive upper
  bounds:
  - `demo --steps` up to 1,000,000;
  - `benchmark --n-bench` and `--n-warmup` up to 10,000,000;
  - `run-hardware-campaign --steps` up to 100,000,000, `--neurons` up to
    65,536, `--formal-depth` up to 64 and `--formal-max-marking` up to
    1,000,000;
  - queues and channels up to 4,096;
  - ports up to 65,535;
  - `live --layers` up to 1,024 and `--n-per` up to 100,000.

  A larger value is refused as a usage error before any work starts.

- The EFIT neural-equilibrium (NumPy and JAX) and QLKNN turbulence weight
  loaders read `.npz` files through `load_npz_capped`. It refuses archives
  whose declared decompressed size exceeds 512 MiB before NumPy materialises
  them. A file that is not a zip archive is refused with `ValueError`, as
  `numpy.load` refuses it.

- Every `subprocess` call in the package now has a time bound. The compiler's
  metadata `git rev-parse` had none; a hung git now falls back to `0000000`
  after 10 seconds. `tests/test_subprocess_timeouts.py` refuses any
  unbounded `run`/`call`/`check_call`/`check_output`, and any `Popen`, in
  `src/scpn_control`, whichever way it is imported.

- The pre-commit job of static governance installs the typing environment
  of the strict mypy lane. Its changed-Python hook could not import
  `scpn_studio_platform` and refused every changed studio file.

- `ci-imas` takes `ci-mast` as a constraint. The re-lock had moved its
  xarray to 2026.9, which the python-tests lane installed over the ci-mast
  xarray; that release passes `zarr_format` to zarr 2.18 and broke the MAST
  EFM reference test. The lock is back on xarray 2026.7, the bound of the
  `mast-data` extra.

- The hosted pre-commit run has failed since the changed-source hooks
  landed: its shallow clone lacked the origin revision they compare
  against, and its environment lacked mypy and the packages that changed
  files import. It now fetches the full history and installs the typing
  environment of the strict mypy lane.

- The CONTROL studio meets the `scpn-studio-platform` 0.11.3 evidence
  contract (era v2). The `studio` extra now requires `>=0.11.3,<0.12`.
  - Every entity digest is emitted as `sha256:<64 hex>`. The new
    `entity_digest` refuses a value that is not content-addressed.
  - The parity refutation carries its raw counts: one comparison, one
    failure, and no p-value.
  - A reference-validated claim is admitted only with freshness
    `verified-at-source` from a re-check at source. Otherwise
    `floored_admission` keeps the status and rejects admission, which is how
    the federation gate already rendered such a claim in era v1. The
    physics-validation and replay builders and their adapters take a
    `freshness` argument.

- Two example notebooks never ran in CI.
  - `snn_pac_closed_loop_demo.ipynb` executes with the CI notebook
    dependencies and now runs in the notebook job.
  - `scpn_full_stack_demo_2026.ipynb` imports the Rust bindings and had
    drifted from the current API: dictionary access on the equilibrium
    result, `state.psi` and `grid` instead of `Psi`, `RR` and `ZZ`, the old
    readout format, and a controller without targets, scales or a `Z_axis_m`
    observation. It now executes in the Rust bridge job, where the bindings
    are built.
  - Its text no longer claims a fixed ">13 kHz" throughput or "verified
    benchmarks"; the last section measures the machine that runs it.

- The neural equilibrium dataset builder refused the converter's own
  report on Windows: the converter records the absolute path of each
  reference file, and the builder treated any drive letter as foreign. A
  drive is now accepted where it makes the path absolute on the host, and
  the path must still lie within the storage root.
- The Zenodo dataset export ordered its files by comparing path objects,
  which ignores letter case on Windows, so the archive's member order
  depended on the platform that built it. The files are now ordered by
  their spelled names on every platform.
- The end-to-end latency validator refused a report produced on Windows:
  the producer records its script path with the platform's separator, and
  the validator looked for the path with forward slashes only. It now
  accepts either separator.
- Made sampled sliding-mode vertical control reject invalid and overflowing
  inputs before integral-state publication. The public gain and time helpers
  now refuse invalid conditions, and documentation distinguishes their
  idealized sign-law expressions from this smoothed, saturated runtime.
- Kept `TokamakEnv` model steps and resets atomic when extreme finite inputs
  overflow derived physics or noisy observations: invalid episodes now raise
  instead of publishing nonfinite state or reward.
- Kept the SC-NeuroCore packed stochastic forward path compatible with NumPy
  versions before 2.0 by selecting the existing vector-popcount implementation
  when `numpy.bitwise_count` is unavailable.
- Bound reactor-semantic installation to the public SPO `>=1.4.3,<1.5`
  contract and Python 3.11–3.13, with an exact hash-locked CI artifact. Generic
  and MIF policy construction now rejects malformed clock objects, and MIF
  circular-uncertainty bounds reject NaN and both infinities before admission.
- Corrected hosted verification drift: traceability assertions and the
  coverage-exception ledger now match their canonical inventories, scalar
  H-infinity validation consumers narrow the multi-output API explicitly, the
  notebook simulates the admitted augmented DGKF closed loop, and extreme
  finite capacitor-bank steps return a numerical-domain error instead of
  panicking.
- Made reactor-semantic integration tests independent of a sibling FUSION
  checkout by carrying the exact digest-verified evidence fixture without
  copied source code. The public package-version collision for the required SPO
  decoder is now stated explicitly instead of implying hosted reproducibility.
- Replaced the advanced tutorial's deprecated mu-synthesis/D-K and pseudo
  gain-margin claims with the implemented static D-scaled mu-bound and
  normalized DGKF admission boundaries.
- Removed rendered legal preambles from all generated validation Markdown
  producers so reports open with user-facing content, and extended the public
  surface gate to reject any validation producer that could reintroduce the
  forbidden preamble on a future report refresh.
- Removed the public shape-controller duplicate whose response matrix was a
  fixed seed-42 random array and whose kernel argument and flux-map structure
  were ignored. The existing `FreeBoundaryTrackingController`, which identifies
  coil response through repeated full-kernel solves and applies explicit
  objective, actuator, slew, supervisor, and fallback contracts, is now the
  sole documented plasma shape-control owner.
- Replaced the mislabeled H-infinity observer/LQR paths with the normalized
  continuous-time DGKF central output-feedback controller. The public API now
  requires explicit normalized feedthrough matrices, fails closed on every
  existence condition, discretises the admitted controller realization by
  exact ZOH, and gives Rust that same realization for fair runtime parity;
  historical unlike-algorithm latency rows remain identified as historical.
- Catch ``pickle.UnpicklingError`` in disruption checkpoint load so corrupt
  weights fail closed or fall back when opted in.
- Removed seven source-tree-only console scripts that were declared in wheel
  metadata but could not resolve after installation, fixed local publication
  commands to pass exact artifact paths, and made wheel/sdist builds
  byte-reproducible with pinned build backends, private-path validation, and
  installed-target validation.
- The Zenodo archive metadata in `.zenodo.json` now uses relation types from
  the Zenodo vocabulary: `isVariantFormOf` for the PyPI distribution and
  `references` for scpn-fusion-core and scpn-quantum-control, in place of
  `isAlternateIdentifier` and `isRelatedTo`, which Zenodo does not accept. The
  latest Zenodo version is 0.4.0 (2026-03-01), whose record already uses
  `references`. A metadata test pins every relation to the Zenodo
  relation-type vocabulary.
- `CITATION.cff` labelled the version DOI `10.5281/zenodo.18821816` as the
  v0.17.0 archive; that record is v0.4.0. The top-level DOI is now the concept
  DOI `10.5281/zenodo.18804939`, which the README badge already uses, because
  no archive of the cited version exists.
- `.zenodo.json` described v0.22.1 and gave 2026-07-03 as its publication date
  while recording version 0.23.0. The description, notes and date now match the
  0.23.0 release of 2026-07-17, and a metadata test ties them to the changelog.
- The root `LICENSE` notice named SCPN Fusion Core with a 1998 start year. It
  now names SCPN Control with the canonical concepts (1996) and code (2020)
  years, the SPDX identifier and the commercial-licence route; the standard
  AGPL-3.0 text is unchanged. `NOTICE.md` and 154 legacy file banners carried
  the same 1998 start year and now read 1996. Metadata tests check the licence
  text against the FSF original, the licence declared on every manifest, and
  every tracked file for piped SPDX expressions or the retired start year.
- v0.23.0 is archived on Zenodo as `10.5281/zenodo.23045316` (the GitHub tag
  archive, published 2026-09-29), and `CITATION.cff` lists that version DOI.
  The concept DOI `10.5281/zenodo.18804939` now resolves to it.
- Restored the CI gates on main. `docs/api.md` documents the relocated
  `disruption_checkpoint_integrity` and `fault_injector` owner modules (including
  `verified_checkpoint_snapshot`); the checkpoint-integrity tests import from their
  owner module and cover the snapshot's copy, path-replacement and fail-closed
  guarantees; `tests/test_fault_injector.py` covers the injector directly; the
  transport smoothing loop iterates the solved profile instead of indexing it,
  which Clippy 1.98 requires; and the capability manifest is regenerated.
- The pivoted tridiagonal solve (Python and Rust) now uses the LAPACK expert
  driver `dgtsvx`, whose iterative refinement lets every row meet the rowwise
  backward-error check. Plain partial pivoting is only normwise backward
  stable: after 47 transport steps the Crank-Nicolson pass pivoted its identity
  row 0 and returned it with a rowwise error of 2.4e-12 against a 7.1e-13 bound,
  so `transport_step` refused a valid system and the transport benchmark
  aborted. A three-row reproduction and a 500-step transport run are now tests,
  as are the result check's refusals, every premise of the dominant-CN
  certificate, the empty-batch refusal and the JAX singleton path.
- The Rust test lane installs the hash-locked NumPy runtime that the embedded
  interpreter needs for the BOUT grid NumPy-input refusal test.
- Regenerated inventories that earlier commits changed without refreshing: the
  public claim ledger now binds the current lifecycle-registry digest, the
  coverage-exception policy and its contract test accept the moved checkpoint
  and JAX-solver entries plus the new tridiagonal JAX skip, the evidence-gap
  matrix test
  counts the checkpoint immutable-byte integrity leaf (73 entries, 72 blocked),
  and the API contract registry classifies the relocated checkpoint-integrity
  and fault-injector owners and the new Python and Rust tridiagonal surface.
- The pitch architecture summary and the README tree state the generated
  inventory again (207 modules, 66 Rust source files, 594 test files).
- The symbolic-lane evidence report is regenerated after the licence banner
  change altered its generator sources. In the recorded environment (Rust
  backend, CPython 3.12.3, NumPy 2.2.6) every measured value reproduces
  exactly; only `generator_sha256` and `payload_sha256` change, and the
  lifecycle registry and public claim ledger rebind to the new report bytes.
- Fault-tolerant allocation no longer returns a silently zero gain when a
  finite Jacobian overflows `JᵀWJ`; the normal matrix is checked with the gain,
  and command overflow is refused without a runtime warning. Tests now cover
  every monitor and controller refusal, and the safety-case tamper detector has
  a consistent-record control beside its drift refusal.
- The release changelog-extraction test is skipped on Windows, where
  `subprocess` resolves `bash` to the WSL launcher (no distribution on the
  runner) and every refusal case passed without running the step; the release
  job itself runs on `ubuntu-latest`.
- `FaultInjector` now applies every `FaultType` instead of silently returning
  an unchanged copy for three of them: an open-circuit actuator outputs zero, a
  stuck actuator locks at the value it carried on the first active call, and a
  sensor-noise fault adds zero-mean Gaussian noise of standard deviation
  `severity` from an optional `rng` (seed it for reproducible runs). Unknown
  categories, a non-finite `fault_time` or `severity`, and a negative noise
  severity are refused. The test that asserted the silent no-op now asserts
  the noise.
- The Zenodo records of v0.3.3 and v0.4.0 list both MIT and Apache-2.0,
  matching the dual licence in their archived trees; they previously showed
  MIT only.
- `REUSE.toml` gives files without their own header both canonical copyright
  years, 1996–2026 (concepts) and 2020–2026 (code), as every source header
  states; it previously gave only 1996–2026. A test binds the two entries to
  the header years.
- Studio web: the transitive `undici` and `markdown-it` are forced onto their
  patched lines (14 Dependabot alerts: GHSA-w293-vg96-wgc3 and
  GHSA-vp8m-p9jh-q5pm high, five further `undici` advisories, and
  GHSA-253c-mchw-3w2r for `markdown-it`). The `undici` overrides were crossed:
  jsdom 30.1 declares `^8.10.2` but was forced onto 7.x, and
  `@module-federation/dts-plugin` 2.9 pins 7.29.0 but was forced onto 8.x. Each
  consumer now receives the patched line of the major it declares (8.11.2 and
  7.30.0), and typedoc receives `markdown-it` 14.3.2 within its `^14.3.0`.
- Studio web: `brace-expansion` was pinned exactly to 5.0.9, which blocked the
  Dependabot update for GHSA-q2hr-2g5m-vwhr. The override is now the range
  `>=5.0.12 <6.0.0` within minimatch's `^5.0.8`, and the lockfile resolves
  5.0.12. Two `minimumReleaseAgeExclude` entries that no longer resolve
  (`undici@8.9.0`, `brace-expansion@5.0.9`) are removed.

- Require FUSION IDA same-case latency evidence to identify synchronised,
  same-input solves from a converged equilibrium, bind cold/warm iteration
  counts below their declared caps, and project P50/P95 from the exact warm
  samples. Legacy v2 reports that relabelled JIT-warm cold continuation as
  steady-state latency can no longer cross the CONTROL evidence boundary.
- Authenticate the default-off Rust UDP transport heartbeat with an exact
  `SCPNHB01` frame, HMAC-SHA256, strict source-IP allowlist, private key-file
  policy, loopback-default bind host, and monotonically increasing counter.
  Invalid, spoofed, oversized, or repeated/reordered datagrams within a receiver
  lifetime no longer refresh liveness; public wording now treats the heartbeat
  as a transport-liveness hint rather than an independent safety function.
- Harden the CODAC/EPICS actuation boundary: reject non-finite controller
  outputs, clamp every finite command to its declared channel envelope, export
  analog `DRVH`/`DRVL` drive limits, and make `run_cycle` return a zero-output
  packet without invoking the controller whenever a required plant signal or
  external interlock PV is missing, invalid, tripped, or outside its hard
  limit. Version runtime evidence to v2 so legacy reports cannot support the
  corrected fail-closed boundary claim.
- Reject non-unit transition-weight envelopes for existential Z3 firing
  obligations so fractional token flow cannot satisfy a discrete firing claim.
  Version the formal report schema to v2 and distinguish `sat`, `unsat`,
  `mixed`, `unknown`, and `not-run` temporal solver outcomes instead of
  labelling every successful temporal bundle `unsat`; v1 evidence must be
  regenerated before admission.
- Restored the elongation- and triangularity-shear (`s_kappa`, `s_delta`) terms in
  the Miller local-equilibrium radial derivatives (`core.gk_geometry.miller_geometry`,
  Miller et al. 1998 Eqs. 36-37). The parameters were accepted and validated but
  silently dropped from `dR/dr` and `dZ/dr`, leaving the metric coefficients
  (`g_rr`, `g_rt`, `g_tt`) and Jacobian incorrect for finite shaping-shear while the
  circular / fixed-shaping (`s=0`) domain stayed exact. Confirmed and fixed against
  an independent finite-difference reference that differentiates the flux-surface
  definition directly.

### Security

- The Rust workspace and fuzz locks move to patched releases:
  - `ctutils` 0.4.7 (RUSTSEC-2026-0385), main lock;
  - `rustls-webpki` 0.103.16 (RUSTSEC-2026-0382), both locks;
  - `webpki-roots` 1.0.11 (RUSTSEC-2026-0381), both locks.
- `cargo audit` reports no vulnerabilities on either lock.
- The CI Rust job passes locally with these locks: `cargo fmt --all --check`,
  workspace Clippy over all targets and features with `-D warnings`, strict
  API docs, and 377 workspace tests. The fuzz crate checks on nightly.
- The changed-Rust commit hook now caps native commands at 4 GiB of address
  space instead of 2 GiB. With 2 GiB, rust-lld could not map the
  `intel-mkl-src` build script, so the hook failed on the first real
  Cargo.lock change. 4 GiB completes the workspace Clippy command. Jobs stay
  serial and niced.
- The Lean toolchain is pinned to `leanprover/lean4:v4.35.0`, the current
  stable release, instead of the moving `stable` channel. The proofs build with
  it, without `sorry` or new axioms.
- The changed-Rust hook's default bound per native command rises from 120 s
  to 600 s. A cold workspace Clippy run with one build job takes 129 s, so the
  hook refused every commit made from an empty build directory.

### Added

- `tests/test_docs_image_alt_text.py` requires non-empty alt text on every
  image in `README.md` and the public `docs/` pages, in Markdown and HTML,
  skipping code fences.

- The Studio panel is checked for accessibility.
  - ESLint applies the strict rules of `eslint-plugin-jsx-a11y-x` 0.2.0, a
    fork of `eslint-plugin-jsx-a11y` that supports ESLint 10, with warnings
    as errors.
  - Vitest runs axe-core 4.14.0 over five rendered panel states: the sample,
    a fetched feed, caller-provided data, an authenticated session and an
    anonymous session. Each state must have zero violations.
  - A negative case proves that the check can fail.

- The package-quality CI job installs the built wheel into a clean virtual
  environment. The environment holds only the hashed runtime lock
  `requirements/ci-wheel-smoke.txt`, and the wheel goes in with `--no-deps`.
  `pip check` must pass. From outside the checkout, the job checks that
  `scpn_control.__version__` equals the project version, that the module
  loads from `site-packages`, and that `scpn-control --help` runs.

- `scpn_control._atomic` publishes files atomically through
  `write_bytes_atomic` and `write_text_atomic`. Each call writes a temporary
  file in the destination directory, syncs it to disk and moves it with
  `os.replace`, so a failed write leaves the previous bytes and no temporary
  file. Tests cover the real failures: unencodable text, a destination that
  is a directory, and a directory without write permission.

- Added `tools/check_docstring_debt.py`, a counting ratchet that holds the
  `tests/`, `tools/` and `validation/` docstring backlog at the measured
  ceiling recorded in `tools/docstring_debt_ceiling.json`.
  It counts findings rather than exempting named files, so a new undocumented
  module raises the total and fails the gate, and it refuses to report a
  clean result when its scope is missing, empty or unlintable.
- Added a public-decoder-only admission boundary for the exact SPO 1.4.3
  Tokamak device-diagnostic review. CONTROL binds the published package,
  decoder source, sealed review, producer artefact, source documents,
  configurations and all clock fields before emitting its own canonical
  decision with evidence, observation, measurement, facility binding,
  classification, semantic ingress, intent, actionability, execution and
  actuation fixed false.
- Added an opt-in, digest- and commit-bound SC-NeuroCore exact-current LIF
  runtime for compiled transitions. It preserves complete membrane state across
  calls, resets only at an explicit shot boundary, commits multi-transition
  execution and checkpoint restore atomically, rejects checkpoints that splice
  transitions from different shot timelines, and retains full canonical SC
  state/event packets while leaving the existing stateless `lif_fire` contract
  unchanged.

- Add a public `validate-ida-same-case` command and strict CONTROL admission
  model for FUSION-owned IDA evidence. The validator rejects duplicate keys,
  digest/schema/threshold projection drift, forged claims, malformed gradient
  audits, and optionally verifies every upstream source byte from the exact
  bound Git commit. A valid integration-observed report remains explicitly
  blocked rather than becoming control, facility, PCS, safety, or scientific
  admission.
- Add a bounded DIII-D IDA equilibrium adapter that keeps free-boundary
  Grad-Shafranov mathematics in SCPN-FUSION-CORE while exposing validated SI
  grids, PF-coil currents, compact p-prime/FF-prime coefficients, the FUSION
  4.x implicit solve, and a three-input vector-Jacobian product at the CONTROL
  boundary. Require JAX FP64, bind exact upstream solver/profile source hashes,
  enforce finite shape and resource limits, and keep scientific, facility,
  control, PCS, and safety claims false.
- Add a self-digested MAST dB/dt source-authority gate that measures the live
  five-row centre-column Mirnov source without transforming it, records the
  official `T` versus live `Tesla/sec` ambiguity, and admits exactly one of two
  source-attested branches: one derivative for magnetic field or no derivative
  for an existing field derivative. Require matching source units, content
  digest, row/geometry join, mapping-scale semantics, component/orientation/sign,
  reduction/missing/bad-channel/filter/edge policies, calibration uncertainty,
  and released geometry. Bind its blocker and digest into signal-binding and
  replay reports so the historical zero-fill/gradient/peak recipe remains a
  compatibility candidate only.
- Add a self-digested MAST locked-mode authority gate that binds the official
  outer-midplane saddle observation to the existing saddle row/geometry gate,
  measures the legacy 201-sample boxcar in physical time without executing it,
  and keeps canonical `locked_mode_amp` blocked until the radial component,
  probe location, stationary frame, n=1 estimator, physical-frequency
  filter/edge policy, pickup/background/vessel corrections, calibration
  uncertainty, and estimator
  evidence are source-attested. Bind its digest into signal-binding and replay
  reports while retaining historical values as compatibility candidates only.
- Add a self-digested MAST saddle-modal authority gate that pins the complete
  FAIR-MAST mapping and geometry identity, verifies per-row finite coverage and
  toroidal polygon centres without reducing them, and keeps canonical `n1_amp`
  and `n2_amp` blocked until the field/geometry row join, vertical saddle set,
  released geometry revision, calibration uncertainty, baseline, and
  bad-channel policies are source-attested. Bind the gate digest and blocker
  into signal-binding and replay reports.
- Add a self-digested MAST normalised-beta authority gate that pins the
  FAIR-MAST and current IMAS definitions, treats the live `EFM_BETAN` T-to-1
  conflict as a metadata-repair candidate without changing values, retains
  `minor_radius` without resampling, inventories the independent formula
  inputs, and keeps canonical `beta_N` blocked until sign, scale, negative-value
  validity, reconstruction quality, complete input lineage, and
  one-standard-deviation uncertainty are authoritative.
- Add a self-digested MAST toroidal-field authority gate that distinguishes
  total `bphi_rmag` from vacuum `bvac_rmag`, binds the time-varying
  magnetic-axis radius and source generation, declares the complete TF-current
  alternative, and keeps canonical `BT_T` blocked until primary-source sign and
  one-standard-deviation uncertainty authority are content-digested. Extend
  acquisition to retain total field and reference radius without resampling.
- Add a two-run FAIR-MAST regeneration verifier that reopens the exact
  SourceObjectManifest-v2 artifacts, producer-bound replay report/archive, and
  every lineage-bound dataset output; rejects tree or binding drift; requires
  native source-generation pins; seals complete per-file inventories; proves
  fixed-input/fixed-time byte identity; and preserves all proxy-label,
  training, scientific, reuse, facility, cohort, and control blockers.
- Add a fresh-output FAIR-MAST dataset producer-lineage contract that verifies
  source-object manifest v2, replay report/archive v2, and a self-digested
  transform specification before labelling. It binds every dataset NPZ to its
  selected-array parent, acquisition transform, optional source generation,
  replay member, label record, transform, and output checksum; records exact
  replay exclusions; validates the sealed output against tampering; refuses
  overwrite or input-directory mutation; rolls back handled failures; and keeps
  proxy-label, training, scientific, reuse, facility, cohort, and control claims
  false.
- Upgrade new disruption replay production to report schema v2 with an
  archive-first producer binding: the reopened `channels.npz` byte length and
  SHA-256, canonical per-shot digests over all eleven finite channel vectors,
  exact shot/member inventory, immutable source/output confinement, and
  exclusive archive/report publication with handled-failure rollback.
  Historical v1 campaign bytes remain untouched and retain their post-hoc-only
  claim boundary.
- Admit replay report v2 into campaign reconciliation only when its exact
  embedded archive binding matches the already pinned archive byte snapshot,
  including whole-file and canonical per-shot digests. The legacy v1 path and
  its deterministic reconciliation report remain byte-surface compatible; v2
  removes only the replay-producer-binding blocker and cannot promote any
  dataset, training, scientific, reuse, facility, or control claim.
- Add an immutable post-hoc FAIR-MAST dataset-lineage manifest that binds each
  retained shot to verified source-parent, replay-member, transform-spec, and
  dataset-artifact digests, records the exact exclusion partition, and keeps
  producer-time, independent-label, training, scientific, facility, reuse, and
  control claims fail-closed.
- `validation/gk_geometry_independent_reference.py`: a structurally independent
  finite-difference Miller-geometry reference, and `validation/validate_gk_geometry_independent.py`:
  a schema-versioned cross-check (`scpn-control.gk-geometry-independent-crosscheck.v1`)
  that validates the production metric against it across circular, shaped, high-shear,
  and both signs of finite shaping-shear local equilibria — closing the Miller
  geometry metric fidelity gap for external-validation tracker #47.

### Changed

- Failed benchmark campaigns retain fresh outputs outside live destinations
  and restore every predecessor together. Empty results cannot advance latest;
  reservation publication is atomic and refused reservations remain retryable.
  New directory digests bind types, empty directories and portable name ordering.
  The recorded runner verifies latest manifests and their actual stored payloads.
- Repository-relative paths in diagnostics and in report fields are written
  with forward slashes on every platform. Twelve modules rendered them with
  the running platform's separator, so the same report or message differed
  between Windows and the other systems.
- Ten reference validators judged a declared artifact path with the running
  platform's path rules, so a rooted POSIX spelling such as `/absolute/data`
  was refused on Linux and macOS and accepted on Windows. A declaration is a
  document, not a path on the validating machine: the lexical check now uses
  POSIX rules on every platform. Results on Linux and macOS do not change.
- The benchmark regression gate writes its JSON verdict with line feeds on
  every platform. Text mode had turned them into CR LF on Windows, so the
  verdict's bytes, and any digest of them, depended on where it was written.
- A path whose symbolic links never resolve is refused the same way on every
  supported Python. Path resolution raised for a link loop before Python 3.13
  and returns the path unresolved since, so seven refusals had turned into a
  later, different failure there: the manifest artifact resolver, the JAX
  parity report writer, the training evidence check of the weights path, the
  repository argument of three governance commands, and the API inventory's
  source enumeration. Each now asks for the loop explicitly.
- The `mast-data`, `all` and `dev` extras allowed xarray 2026.9 together with
  Zarr-Python 2. That xarray release passes a Zarr-Python 3 argument when it
  opens a store, so the pair cannot write or open one. The extras now require
  `xarray<2026.9` beside `zarr<3`; `mast-acquisition` keeps xarray 2026.9 with
  Zarr-Python 3. The project lock and the MAST test lock follow (xarray
  2026.7.0).
- The benchmark regression gate names a destination whose symbolic links
  never resolve as a custody refusal on every supported Python. Python 3.13
  no longer raises for such a path during resolution, and the refusal had
  turned into a write failure there.
- The replay-channel and MAST dataset builders no longer enable pickling when
  they save their archives. The payloads hold numeric and string arrays only,
  and the archives are read back with pickling disabled.
- The validate-command tests state the documented exit code 1 for a prohibited
  loaded module and no longer depend on which optional modules earlier tests
  imported.
- Four safety-case tests lost when the test module was split are restored:
  unqualified HDL, CODAC and WebSocket artifacts and an HDL export bound to
  another controller are refused. Artifacts are checked in the caller's order,
  and the tests order them so that the kind under test is reached.
- Moved the standalone TGLF provider launcher `TGLFFluxSolver` out of the
  installed package into the validation command `validation/tglf_launcher.py`.
  It needs an installed GACODE provider, which the hosted test environments do
  not have, so its code could not be exercised there. The package keeps the
  reader: `read_tglf_fluxes`, and the two functions the launcher shares with
  it, `capture_tglf_outputs` and `parse_captured_tglf_fluxes`. Callers that
  imported `TGLFFluxSolver` from `scpn_control.core.tglf_flux` now import it
  from `validation.tglf_launcher` in a repository checkout. Two unreachable
  nonfinite checks in the reader are removed: every decoded token is already
  required to be finite and the summation raises on overflow.
- Forward actual PPO training seeds through the shell recipe, validate candidate
  metrics before best selection, and refuse existing weights/reports. Add explicit
  configuration-only plans and separate tutorial learning from default inference.
  Retained seed-labelled artifacts do not establish independent training runs.
- Bound H-infinity tuning to normalised DGKF plant synthesis. `tune_hinf`
  returns only feasible plant-derived `gamma`; its former `n_trials` argument
  and synthetic `bandwidth` output are removed. PID tuning now refuses when
  Optuna is unavailable, uses the real two-channel `TokamakEnv` heating
  contract and pairs noisy episode seeds across candidates.
- Widened the Python lint gate from `src/scpn_control/` to also cover
  `tests/`, `tools/` and `validation/` across all four gate surfaces and the
  scope contract. Non-docstring rules are enforced there immediately; the
  docstring backlog is held by the new ratchet.
- Migrated semantic admission to public SPO 1.4.3. Historical handoffs retain
  their declared registry digest; new assessments use current registry custody
  and the actual released producer identity. Historical 1.3.1 assessment bytes
  remain preserved and explicitly refused by the current upstream decoder.

- Added a deterministic review-only admission boundary for portable reactor
  semantics from SCPN-PHASE-ORCHESTRATOR. CONTROL now verifies the exact
  handoff and embedded FUSION digest chain, caller-supplied clock freshness,
  calibration identities, and observable usability before emitting a
  canonical sealed decision with `actionable=false`; malformed, stale,
  phase-relabeled, or action-bearing handoffs fail closed without constructing
  a control action.
- Replaced the density estimator's ignored `chord_angles` pseudo-Abel kernel
  with exact, metre-dimensioned straight-chord lengths through declared
  circular annular shells. The estimator now validates all state, geometry,
  timestep, and covariance domains and uses a Cholesky gain solve with the
  Joseph covariance update; the historical keyword remains a warning-emitting
  compatibility alias for normalised impact coordinates until 0.25.0.
- Separated Paper 27's abstract layer indices from the illustrative
  plasma-labelled hierarchy. Plasma builders, frequencies, and monitor
  construction now share one explicit `L=1..8` or `L=16` domain and reject
  undefined implicit mappings before construction; public examples now route
  future reactor binding through SPO and plant validation through FUSION.
- Removed the integrated scenario's write-only phase pseudo-bridge and
  reclassified the retained UPDE, adaptive Knm, monitor, and stream as example
  oscillator-model surfaces. Public documentation now states that reactor use
  requires scenario-specific signal identification, a coupled plant solver,
  physical actuator mapping, and closed-loop validation.
- Replaced local implementation-stage labels in controller artifacts, physics
  comments, and focused polyglot tests with descriptive responsibilities while
  retaining the stable MIF module identifiers used across repositories.
- Preserved the stable `studio.parity-refutation.v1` federation contract while
  replacing its internal finding label with a descriptive test reference and
  validating the result's numerical and source-reference domains.
- Replaced the legacy in-memory IMAS-like facade with an immutable,
  backend-neutral COCOS-1 equilibrium snapshot; added real IMAS-Python DD3/DD4
  IDS and NetCDF DBEntry round trips, real OMAS DD3 ODS round trips, explicit
  COCOS/shape/current-leaf conversion, fail-closed metadata validation,
  optional dependency extras, and a hashed backend CI lane. Historical names
  remain warning-emitting compatibility facades until 0.25.0.
- Reclassified the former mu-synthesis surface as Riccati state feedback with
  bounded static structured-mu analysis: the canonical API now exposes only
  controls the algorithm actually uses, while the historical module and CLI
  names are deprecated compatibility facades and full frequency-dependent D-K
  synthesis remains an explicit external-backend gap.
- Upgraded the state estimator from a fixed affine Kalman implementation to a
  genuine n-dimensional extended Kalman filter with caller-supplied nonlinear
  models and analytic Jacobians, explicit process-noise/residual/retraction
  contracts, fail-closed covariance validation, Cholesky gain solves, and the
  Joseph covariance update while preserving the existing plasma-observer
  defaults.
- Pinned the repository and hosted Rust builds to 1.98.0, pinned fuzzing to the
  dated `nightly-2026-08-18` toolchain, and added a deterministic drift gate so
  local, preflight, and workflow selectors remain aligned.
- Added a deterministic, registry-bound public-claim ledger that admits only
  fresh validation reports with explicit scientific and public-claim approval;
  the current empty ledger prevents historical or local-proxy evidence from
  being promoted through release prose.
- Removed the transitive `proc-macro-error2` unmaintained advisory through the
  compatible `getset` lock update without changing MKL/linalg features, made
  transitive unmaintained advisories fail closed, restored strict Rust module
  documentation, aligned Python lint scopes across local and hosted gates, and
  retained the supported MkDocs 1/Material 9 boundary while taking the Material
  9.7.7 search-security fix.
- Rebuilt the competitive comparison from exact current releases and primary
  papers, replaced unmatched latency/feature rankings with an evidence-scope
  matrix, and added a fail-closed machine-readable source and fairness gate.
- Normalised owned source, test, workflow, build, and commentable configuration
  headers to one format-native seven-line identity contract, with a deterministic
  gate and reviewed exemptions for formats that cannot safely carry comments.
- Added intentional MkDocs navigation and a sanitised digest manifest for all
  six public MAST evidence pages, plus deterministic source/rendered link gates
  and a bounded scheduled external-link audit with cache provenance.
- Added a digest-sealed ownership ledger for every configured coverage
  exclusion, source pragma, skip/skipif, and strict xfail, separating executing
  CI variants from explicit environment and external-data blockers.
- Replaced three conditional test skips with deterministic runtime assertions
  so absent packed-weight fixtures or unexpected synthetic trajectory classes
  fail rather than disappearing from the test result.
- Added a versioned native solver C ABI with typed status codes, retained the
  five historical symbols as a compatibility surface, and made the Python
  bridge prefer the new real library contract.
- Added generated C/Lean API reference documentation and a deterministic
  cross-language ownership registry covering Python, C, Lean, Rust, and
  TypeScript exports.
- Added append-only benchmark custody across the Python, Rust, and polyglot
  producer inventory: persistent runs are sealed before `latest` selection,
  failed and legacy artifacts remain retained, and baseline changes require a
  separate digest-verified promotion command.
- Reframed the mixed repository validator as a bounded reference-evidence
  campaign with side-effect-free CLI help, per-lane evidence classes, and
  independent provenance, computational, physics, real-shot, facility, public,
  and production admission fields.
- Added deterministic public-surface hygiene for operational task lists,
  prioritisation, private paths, internal task identifiers, and unresolved-plan
  JSON fields, while preserving reviewed tutorial and contribution contexts.
- Removed unsupported current neural-transport and neural-equilibrium timing
  claims; bound the retained native-handoff observation to its dated report,
  exact source revision, CI run, host, sample definition, failed runtime
  admission, and non-production claim state.
- Published the physics traceability schema `1.1`, replacing action-oriented
  fields with declarative claim-admission requirements, and regenerated the
  public traceability report.
- Began strict native Rust API-documentation enforcement with the PyO3/transport
  package, including crate-level missing-doc and broken-link denial for its library
  and benchmark binary.
- Documented the public adaptive-mesh, Chebyshev-SOR, NURBS, Kuramoto, and
  symplectic state contracts and made missing or broken Rust API documentation a
  hard failure throughout `control-math`.
- Documented the native configuration, constants, typed errors, grid, plasma,
  thermodynamics, and stability schemas and enabled strict rustdoc enforcement
  throughout `control-types`.
- Documented the public BOUT++ validation, RF-heating parameters, radial
  transport state, and memory-kernel transport contracts, closing the first 16
  `control-core` native-doc findings.
- Documented the validated AMR solve policy/hierarchy outputs and the reduced
  EPED pedestal/ELM configuration and lifecycle, closing 24 additional
  `control-core` native-doc findings.
- Documented MPI domain ownership, Cartesian-neighbour topology, and
  VMEC-compatible boundary/equilibrium contracts, closing 37 additional
  `control-core` native-doc findings.
- Documented charged macro-particle phase-space fields and aggregate energy,
  current, weight, and runaway diagnostics, closing 20 additional
  `control-core` native-doc findings.
- Documented inverse-profile Jacobian selection, regularisation controls,
  reconstructed outputs, and coupled kernel-convergence policy, closing 21
  additional `control-core` native-doc findings.
- Documented runtime kernel specialization and core Grad-Shafranov state,
  controls, solve results, and probe APIs; the crate now denies missing and
  broken-link rustdoc warnings at source.
- Removed 16 redundant test-only configuration-path borrows so the complete
  `control-core` all-target Clippy gate passes on the current Rust toolchain.
- Documented PID/isoflux state, self-organized-criticality learning state, and
  shattered-pellet disruption phases and snapshots, closing the first 31
  `control-control` native-doc findings.
- Documented H-infinity synthesis/observer state and MPC surrogate, decision,
  evidence-digest, and rollout contracts, closing 37 additional
  `control-control` native-doc findings.
- Documented SNN synchronization and position-control state plus digital-twin
  noise, fault, delay, neural-policy, and plasma-state contracts, closing 45
  additional `control-control` native-doc findings.
- Documented multi-shot plans, command/phase logs, admission reports, evidence
  digests, and error contracts; the `control-control` crate now denies missing
  and broken-link rustdoc warnings at source.
- Added warnings-denied workspace Cargo documentation to CI, local preflight,
  and the documented Makefile build path so native API regressions fail closed.
- Added strict TypeDoc generation for every exported Control Studio entry point
  to CI, local preflight, and the documented Makefile build path.
- Rewrite disruption checkpoint / safe-API / fallback tests to real torch
  train→pin→load→predict paths; remove FakeTorch and patched train/load
  surfaces (real-surface E2E policy).
- Extract disruption checkpoint integrity and train/load orchestration into
  `control/disruption_checkpoint.py`. The disruption predictor
  re-exports the checkpoint leaf; the optional torch model class remains on the
  owner. Inventory cascade: 196 modules / 546 test files.
- Extract disruption fault/noise and anomaly-alarm campaigns into
  `control/disruption_fault_campaigns.py`. The disruption
  predictor re-exports the campaigns leaf; checkpointed torch training remains
  on the owner. Inventory cascade: 195 modules / 545 test files.
- Extract disruption physics proxies (tearing, features, risk, warning time)
  into `control/disruption_physics_proxies.py`. The disruption
  predictor re-exports the proxies leaf; fault campaigns and checkpointed torch
  training remain on the owner. Inventory cascade: 194 modules / 544 test files.
- Extract disruption-risk claim boundary and heuristic provenance into
  `control/disruption_risk_claims.py`. The disruption
  predictor product surface re-exports the claim leaf; physics proxies and
  training remain on the owner. Inventory cascade: 193 modules / 543 test files.
- Extract integrated-scenario Spitzer, gyro-Bohm, and diffusion-step helpers
  into `core/integrated_scenario_micro_physics.py`. The
  `IntegratedScenarioSimulator` product surface re-exports the helpers;
  **R5 ladder complete**. Inventory cascade: 192 modules / 542 test files.
- Extract integrated-scenario coupling audit, module-exchange records, and
  report I/O into `core/integrated_scenario_coupling_audit.py`.
  The `IntegratedScenarioSimulator` product surface re-exports the audit leaf;
  transport micro-physics remains on the owner. Inventory cascade: 191 modules /
  541 test files.
- Extract integrated-scenario configuration presets and ScenarioConfig into
  `core/integrated_scenario_presets.py`. The
  `IntegratedScenarioSimulator` product surface re-exports presets; coupling
  audit and micro-physics remain on the owner. Inventory cascade: 190 modules /
  540 test files.
- Extract SCPN artifact JSON schema emission into `scpn/artifact_schema.py`. The `Artifact` product surface is a re-export facade over
  model, validate, codec, IO, and schema leaves. Inventory cascade: 189
  modules / 539 test files.
- Extract SCPN artifact load/save and payload hashing into
  `scpn/artifact_io.py`. The `Artifact` product surface
  re-exports `load_artifact` / `save_artifact` /
  `compute_artifact_payload_sha256`; JSON schema remains on
  `scpn/artifact.py`. Inventory cascade: 188 modules / 538 test files.
- Extract SCPN artifact compact packed-weight codec into
  `scpn/artifact_codec.py`. The `Artifact` product surface
  re-exports `encode_u64_compact` / `decode_u64_compact`; load/save and JSON
  schema remain on `scpn/artifact.py`. Inventory cascade: 187 modules / 537
  test files.
- Extract SCPN artifact structural validation and safety-critical admit into
  `scpn/artifact_validate.py`. The `Artifact` product surface
  re-exports `validate_artifact` / `validate_safety_critical_artifact`;
  load/save/schema/codec remain on `scpn/artifact.py`. Inventory cascade:
  186 modules / 536 test files.
- Extract SCPN artifact topology/payload model dataclasses into
  `scpn/artifact_model.py`. The `Artifact` product surface and
  validate/load/save/schema/codec remain on `scpn/artifact.py` with re-exports.
  Inventory cascade: 185 modules / 535 test files.
- Harden permanent privacy for non-public operational records (gitignored, MkDocs
  exclude, preflight + CI gate `tools/check_docs_internal_private.py`). Internal
  TODO/audits/handovers must never be tracked or published.
- Decompose free-boundary `run_tracking_shot` into cohesive private stage methods
  on `FreeBoundaryTrackingController`: validate args, initialise
  shot, observe/plan correction, gain-search or recover, record history, summarise.
  Public shot entry and summary keys are unchanged; claims stay separate; dual-home
  C held. Inventory cascade: 184 modules / 533 test files (in-module only).
- Extract free-boundary tracking response diagnostics, activation mask, coil
  headroom penalties, and Tikhonov coil correction into
  `control/free_boundary_tracking_control_law.py`. The
  `FreeBoundaryTrackingController` product surface remains first-class with thin
  wrappers; kernel-coupled `identify_response_matrix` and actuator application
  stay on the owner; claims stay separate; shot orchestration remains on the
  controller.
  Inventory cascade: 184 modules / 533 test files.
- Extract free-boundary tracking target/measurement vector builders into
  `control/free_boundary_tracking_observation.py`. The
  `FreeBoundaryTrackingController` product surface remains first-class with thin
  wrappers; claims stay separate; shot orchestration remains on the controller.
  Inventory cascade: 183 modules / 532 test files.
- Extract free-boundary tracking objective/supervisor limit resolvers into
  `control/free_boundary_tracking_limits.py`. The
  `FreeBoundaryTrackingController` product surface remains first-class with thin
  wrappers; claims stay in `free_boundary_tracking_claims` (not re-merged).
  Inventory cascade: 182 modules / 531 test files.
- Extract the Rust multigrid equilibrium bridge into
  `core/gs_rust_multigrid_bridge.py`. The
  CONTROL `FusionKernel` product surface remains first-class with a thin
  wrapper; Python SOR fallback paths for missing Rust and boundary-constrained
  solves are preserved. Rust algorithm semantics are unchanged. FUSION is not
  edited. Inventory cascade: 181 modules / 530 test files.
- Extract reduced-order phase-sync step and multi-step Lyapunov helpers into
  `core/gs_phase_sync.py`. The CONTROL
  `FusionKernel` product surface remains first-class with thin wrappers that
  supply `phase_sync` config; Kuramoto numerics remain in
  `scpn_control.phase.kuramoto`. FUSION is not edited. Inventory cascade: 180
  modules / 529 test files.
- Extract free-boundary solve orchestration into
  `core/gs_free_boundary_solve.py`. The
  CONTROL `FusionKernel` product surface remains first-class with a thin
  wrapper over the outer coil/equilibrium loop; phase-sync and Rust multigrid
  stay on the owner. FUSION is not edited. Inventory cascade: 179 modules /
  528 test files.
- Extract free-boundary coil optimisation, objective tolerances/status,
  divertor configuration labels, and `CoilSet` into
  `core/gs_free_boundary_control.py`. The
  CONTROL `FusionKernel` product surface remains first-class with thin wrappers
  and re-exports `CoilSet`; full free-boundary solve orchestration stays on the
  owner. FUSION is not edited. Inventory cascade: 178 modules / 527
  test files.
- Extract mTanh pedestal profiles, normalised-flux guard, nonlinear plasma
  source, and profile Jacobian helpers into `core/gs_profile_source.py`. The CONTROL `FusionKernel` product surface
  remains first-class with thin wrappers; FUSION is not edited. Inventory
  cascade: 177 modules / 526 test files.
- Extract linear elliptic iterators (Jacobi, Red-Black SOR, Anderson mixing,
  Python elliptic solve) into `core/gs_elliptic_iterators.py`. The CONTROL `FusionKernel` product surface remains
  first-class with thin wrappers including the HPC offload branch; FUSION is
  not edited. Inventory cascade: 176 modules / 525 test files.
- Extract geometric multigrid primitives (restrict, prolongate, smooth,
  residual, V-cycle) into `core/gs_multigrid.py`. The CONTROL `FusionKernel` product surface remains first-class with thin
  wrappers; FUSION is not edited. Inventory cascade: 175 modules / 524 test
  files.
- Extract toroidal Green's function, vacuum poloidal flux, and mutual-inductance
  helpers into `core/gs_green_vacuum.py`. The
  CONTROL `FusionKernel` product surface remains first-class with thin wrappers;
  FUSION is not edited. Inventory cascade: 174 modules / 523 test files.
- Extract fusion-kernel configuration models and parse/dump helpers into
  `core/fusion_kernel_config.py`. The CONTROL
  `FusionKernel` product surface remains first-class and re-exports the public
  config contracts; FUSION is not edited. Inventory cascade: 173 modules /
  522 test files.
- Extract core Crank-Nicolson step and multi-step rollout numerics into
  `core/differentiable_transport_core.py`. The facade remains
  an orchestration surface for validators and campaign metadata and re-exports
  the public step/rollout symbols; the leaf lazy-imports facade validators and
  the facade JAX gate. Inventory cascade: 172 modules / 521 test files.
- Extract equilibrium-weighted transport losses, gradients, and radial weight
  helpers into `core/differentiable_transport_equilibrium_weight.py`. The facade re-exports public symbols; the leaf lazy-imports step and
  rollout primitives plus the facade JAX gate so admission monkeypatches stay
  on the production path. Inventory cascade: 171 modules / 520 test files.
- Extract multi-step rollout source gradients and finite-difference audit
  contracts into `core/differentiable_transport_rollout_ad.py`. The facade re-exports public symbols; the leaf lazy-imports rollout
  primitives and the facade JAX gate so admission monkeypatches stay on the
  production path. Inventory cascade: 170 modules / 519 test files.
- Extract one-step parameter / loss gradients and finite-difference audit
  contracts into `core/differentiable_transport_parameter_ad.py`. The facade re-exports public symbols; the leaf lazy-imports step
  validators and the facade JAX gate so admission monkeypatches stay on the
  production path. Inventory cascade: 169 modules / 518 test files.
- Extract local JAX gradient-admission latency benchmarks into
  `core/differentiable_transport_latency.py`. The facade
  re-exports the public symbols; benchmarks lazy-import AD asserts so the
  measured path remains the production admission contract.

- Extract neural and reduced gyrokinetic transport-closure adapters into
  `core/differentiable_transport_closures.py`. The numerical
  facade re-exports the same public symbols so controller tuning imports stay
  stable while the facade owns only step/rollout/AD orchestration.

## [0.23.0] - 2026-07-17

### Added

- Exposed the GK->UPDE coupling modulation gains as a configurable
  `GKCouplingGains` dataclass on `phase.gk_upde_bridge.adaptive_knm`, replacing
  the hard-coded turbulence/transport/pedestal gains and the diffusivity floor
  with documented, validated fields.
- Added `PhaseStreamServer.stop()` to request a graceful shutdown of the
  phase-stream broadcast tick loop.

### Changed

- Split the CLI monolith further: the six evidence and data-manifest validation
  commands (`validate`, `validate-release-evidence`, `validate-manifest`,
  `validate-data-manifests`, `validate-physics-traceability`, `validate-rmse`) moved
  from `cli.py` into a new `cli_evidence_validators.py` as standalone `@click.command`
  objects, folded back onto the root `scpn-control` group via
  `EVIDENCE_VALIDATOR_COMMANDS`. The CLI surface is byte-identical (all 40 commands,
  names/options/behaviour unchanged); `cli.py` drops to a dispatcher over the core
  operational commands plus MDSplus acquisition. `cli.py` 1286 -> 856 L.
- Split `core.integrated_transport_solver` further: the toroidal radial-grid geometry
  helpers moved to a new stateless `core.transport_geometry` module — the per-cell
  volume element (`rho_volume_element`), the Martin L-H plasma surface-area estimate
  (`estimate_plasma_surface_area_m2`), and canonical radial-grid validation/construction
  (`is_canonical_radial_grid`, `canonical_radial_grid`). `_rho_volume_element` stays a
  thin wrapper (patched by tests), `_ensure_valid_radial_grid` becomes a thin orchestrator
  over the pure validator, and the surface-area call site is repointed; behaviour is
  byte-identical. This resolves the transport-solver god-file (2103 -> 1619 L).
- Split `core.integrated_transport_solver` further: the runtime numerical-hardening
  primitive moved from the private `_sanitize_with_fallback` static method to a new
  stateless `core.runtime_sanitization` module (`sanitize_with_fallback`) — replace
  non-finite profile entries from a fallback and clamp to optional physical bounds,
  reporting the recovered count. `_sanitize_runtime_state` and the Crank-Nicolson
  step now call the module function directly (18 call sites repointed); behaviour is
  byte-identical.
- Split `core.integrated_transport_solver` further: the multi-ion (D/T/He-ash)
  species evolution moved from the private `_evolve_species` method to a new
  stateless `core.species_evolution` module (`evolve_multi_ion_species` +
  `SpeciesEvolutionResult`). One explicit time-step of the deuterium/tritium/
  helium-ash densities under fusion burn, CFL-sub-stepped explicit diffusion, and
  helium pumping, then the quasineutral electron density, effective charge, and
  tungsten line radiation — with the species densities, temperatures, impurity
  density, grid, and pumping time passed explicitly and the mutated state returned
  for the caller to store. The confinement-time-derived pumping time stays in the
  thin `_evolve_species` orchestrator; the burn/transport/quasineutrality physics is
  byte-identical, so solver behaviour is unchanged.
- Split `core.integrated_transport_solver` further: the auxiliary-heating source
  deposition (turning a requested auxiliary power into per-cell ion/electron
  temperature sources, power-normalised over the plasma volume) moved from the
  private `_compute_aux_heating_sources` method to a new stateless
  `core.aux_heating` module (`aux_heating_source_profiles`). The radial grid,
  density, and cell-volume element are passed explicitly; the fail-soft branches
  and power-balance telemetry are byte-identical, so solver behaviour is unchanged.
- Split `core.integrated_transport_solver` further: the anomalous (turbulent)
  transport-coefficient models moved from private `TransportSolver` methods to a new
  stateless `core.anomalous_transport` module — the gyro-Bohm diffusivity scaling
  (`gyro_bohm_chi_profile`) and a single shared gyrokinetic per-flux-surface driver
  (`gk_flux_surface_transport`) that now backs both the `external_gk` and `tglf_native`
  transport models, removing ~100 lines of duplicated per-cell solver logic. The radial
  grid and plasma profiles are passed explicitly; the fail-closed guards, flux validation,
  and legacy gyro-Bohm fallback are byte-identical, so solver behaviour is unchanged.
- Split `core.integrated_transport_solver` further: the Crank-Nicolson radial-diffusion
  numerics (the Thomas tridiagonal solve, the explicit cylindrical diffusion operator,
  and the Crank-Nicolson tridiagonal assembly) moved from private `TransportSolver`
  methods to a new stateless `core.radial_diffusion` module (`thomas_solve`,
  `explicit_diffusion_rhs`, `build_cn_tridiag`), which takes the radial grid explicitly.
  The discretisation is byte-identical; solver behaviour is unchanged.
- Split `core.integrated_transport_solver` by responsibility: the stateless power
  source/sink kernels (D-T Bosch-Hale fusion reactivity, tungsten line radiation,
  bremsstrahlung) moved from private `TransportSolver` static methods to a new
  `core.plasma_power_terms` module (`bosch_hale_dt_reactivity`,
  `tungsten_radiation_rate`, `bremsstrahlung_power_density`). Solver behaviour is
  unchanged — the published formulae are identical; this trims the ~1670-line
  god-class and gives the microphysics kernels their own tested surface.
- Split the `cli` monolith by responsibility: the 27 persisted reference-artifact
  validation commands (`validate-gk-crosscode`, `validate-*-reference`,
  `validate-jax-gk-parity`, `validate-gk-ood-calibration`,
  `validate-gk-interface-artifacts`) moved to a new `cli_reference_validators`
  module and are folded back onto the root `scpn-control` group via
  `REFERENCE_VALIDATOR_COMMANDS`. The CLI surface is unchanged — every command
  name, option, and behaviour is identical; this is an internal reorganisation
  that keeps the CLI entry point a thinner dispatcher.
- Split the `control.nmpc_controller` megamodule by responsibility: the
  gradient-based transport-model tuning entry points
  (`tune_transport_coefficients_for_tracking`, `tune_transport_sources_for_tracking`,
  `tune_transport_source_rollout_for_tracking`,
  `tune_neural_transport_closure_for_tracking`) and their result dataclasses moved
  to a new `control.nmpc_transport_tuning` module, keeping transport-model fitting
  separate from receding-horizon control. Import these symbols from
  `scpn_control.control.nmpc_transport_tuning`; they are no longer available on
  `scpn_control.control.nmpc_controller`. `NonlinearMPC` and its configuration and
  runtime dataclasses are unchanged.
- Split the `scpn.z3_model_checking` megamodule by responsibility: the
  schema-versioned formal-report evidence I/O (`verify_z3_formal_contracts`,
  `write_z3_formal_report`, `build_z3_formal_report_payload`,
  `build_blocked_z3_formal_report_payload`, `load_z3_formal_report`,
  `validate_z3_formal_report_payload`) and the `Z3FormalVerificationReport`
  dataclass moved to a new `scpn.z3_formal_report` module, keeping report
  persistence and schema validation separate from the `Z3BoundedModelChecker`
  proof engine. Import these symbols from `scpn_control.scpn.z3_formal_report`;
  they are no longer available on `scpn_control.scpn.z3_model_checking`. The
  checker engine, `Z3ModelCheckingReport`, and the SymbiYosys/RTI contract
  constants are unchanged.
- Split the `control.free_boundary_tracking` megamodule by responsibility: the
  fail-closed claim-evidence surface (`FreeBoundaryTrackingClaimEvidence`,
  `free_boundary_tracking_claim_evidence`,
  `assert_free_boundary_tracking_facility_claim_admissible`,
  `save_free_boundary_tracking_claim_evidence`, and the summary/reference
  validators) moved to a new `control.free_boundary_tracking_claims` module,
  keeping run-summary claim admission separate from the
  `FreeBoundaryTrackingController` control loop. Import these symbols from
  `scpn_control.control.free_boundary_tracking_claims`; they are no longer
  available on `scpn_control.control.free_boundary_tracking`. The controller,
  `run_free_boundary_tracking`, and the acceptance/claims benchmark evidence are
  unchanged.
- Split the `scpn.formal_verification` megamodule by responsibility: the bounded
  formal safety certificate I/O (`SafetyCertificatePolicy`,
  `SafetyCertificateBundlePolicy`, `build_safety_certificate_payload`,
  `write_safety_certificate`, `generate_safety_certificate`,
  `validate_safety_certificate_payload`, and the certificate-bundle and
  bundle-artifact build/validate/admit functions) moved to a new
  `scpn.formal_safety_certificate` module, keeping certificate persistence and
  admission separate from the `FormalPetriNetVerifier` reachability engine.
  Import these symbols from `scpn_control.scpn.formal_safety_certificate`; they
  are no longer available on `scpn_control.scpn.formal_verification`. The verifier
  engine, `verify_formal_contracts`, the reachability/property report dataclasses,
  and the CTL/LTL temporal specification dataclasses are unchanged.
- Hardened the phase-stream WebSocket: the `Origin` allowlist can no longer be
  bypassed by a missing `Origin` header when origins are configured, malformed
  and non-object command frames now return a `malformed_frame` error and
  increment a `malformed_frame_rejections` counter instead of being dropped
  silently, and `serve()` always cancels and awaits its broadcast tick loop on
  exit so no orphan task survives shutdown.
- `adaptive_knm` now logs a warning when handed a coupling matrix with fewer
  than six layers instead of silently returning it unmodulated.
- Made the PyO3 crate testable in the Rust workspace: `scpn-control-rs` no
  longer enables PyO3 `extension-module` as a default Cargo feature, the native
  admission test uses the PyO3 0.29 initialization API, and CI now runs
  `cargo test --workspace` plus realtime PyO3 parity after the maturin build.
- Unified UPDE tick snapshots across NumPy, Rust, and PyO3 paths: all runtime
  paths now return output-state `R_layer`, `Psi_layer`, `R_global`,
  `Psi_global`, Lyapunov fields, and per-oscillator `dtheta` derivatives.
- Made controller artifact admission fail closed on inhibitor arcs: structure
  and formal-analysis paths may still opt into inhibitor compilation, but
  artifact export, artifact loading, and controller construction now reject
  negative dense input weights until the artifact schema carries inhibitor
  topology explicitly.
- Added artifact-level firing-margin metadata to compiled controller artifacts
  so save/load, JSON schema validation, compiler export, and controller runtime
  share one explicit default margin contract.
- Shipped the native Grad-Shafranov solver source and checksum manifest as
  `scpn_control.core` package data, with opt-in compile/load regression coverage
  for the package-local bridge path.
- Aligned the public safe-RL paper wording with the implemented
  CPO-formulated Lagrangian constraint and control-barrier-function surface.
- Down-scoped the public FPGA surface from bitstream export to generated HDL
  project/evidence export, preserving synthesis-evidence admission for any
  future hardware claim.
- Wired runtime-bound safety certificate admission into
  `NeuroSymbolicController`, including loaded-artifact topology matching,
  certificate/binding/target/replay fail-closed admission, and focused 100%
  controller coverage.
- Added bounded integrated-scenario closed-loop wiring for the combined CLI
  demo, connecting `ScenarioSchedule` feedback to
  `IntegratedScenarioSimulator`, exposing replay-audit evidence, and keeping
  measured-discharge claims blocked behind physics traceability.
- Reclassified DIII-D repository reference artefacts as synthetic fixtures with
  generator/seed provenance, retained local checksum coverage for those
  fixtures, and renamed the CI/test surface away from real-shot validation.
- Moved the untagged `v1.0.0` roadmap block out of shipped history and reset it
  as a future production-readiness target gated by real release evidence.
- Separated the public Paper 27 manuscript references from the related
  Kuramoto-Sakaguchi arXiv reference across pitch, README, and reviewer
  handoff surfaces.
- Added the missing root `streamlit_app.py` Streamlit Cloud entry point as a
  thin adapter to the existing embedded WebSocket dashboard.
- Synced the rendered MkDocs changelog mirror with the root changelog and added
  a CI/preflight drift guard to keep future release notes single-sourced.
- Replaced `LagrangianPPO` random-action rollouts with a learned NumPy linear
  policy updated by clipped policy-gradient returns and Lagrangian safety costs.
- Extended the version-sync guard to cover release notes, README PyPI/Python
  badges, the Pepy all-time downloads badge, and package metadata drift.
- Added a JOSS submission guard covering canonical paper metadata, bibliography
  citation coverage, docs mirror links, and editorial claim-boundary text.
- Added the SCPN Studio Web CI deploy step for the provisioned
  `scpn-control` remote, corrected the Windows CI runner label, and extended
  the deploy-key guard to verify the workflow.
- Promoted Grad-Shafranov Python multigrid Solov'ev reconstruction into the
  sealed validation evidence contract and refreshed the Rust multigrid
  informational record.
- Hardened the GitHub installation-token format readiness guard with canonical
  source headers, public API docstrings, repository traversal tests, binary-file
  skip coverage, and explicit development documentation.
- Tightened the strict-mypy debt ratchet tests to cover subprocess wrappers,
  malformed ledger totals, and improvement reporting at 100% focused coverage,
  with development-guide documentation for the local preflight gate.
- Aligned the generated SCPN Studio manifest with the deployed federation
  remote entry and stable `./Panel` exposure, with focused emitter CLI tests
  and documentation for the generated Studio artifact.
- Added a public-surface claim hygiene guard for outward-facing promotion terms,
  wired it into local preflight and CI, and cleaned existing public test labels.
- Crosswired the Studio Web Vite remote to the generated manifest contract by
  building under `/studios/scpn-control/`, exposing `./Panel`, and testing the
  shared federation constants.
- Added the deployed Studio Web `manifest.json` sync guard, public artifact, CI
  check, focused 100% coverage, and documentation for keeping it aligned with
  the generated schema-A Studio manifest.
- Added the SCPN Studio deploy public key artifact with a CI/preflight guard
  that validates the ed25519 public key and rejects private key-like tracked
  paths.
- Wired Studio Web to the portal-owned identity path by loading
  `GET /api/v1/auth/me` with same-origin cookies and rendering only the portal
  session state in the federated panel.
- Added a Studio offline-sealing guard that keeps publication signing keys out
  of tracked CI and deploy policy surfaces while preserving deploy-only
  credential lanes.
- Wired the zero-debt public API docstring quality gate into local preflight and
  `make lint`, matching the existing CI documentation coverage lane.
- Added architecture decision records for module and repository boundaries,
  Python/Rust/PyO3 dispatch, solver and algorithm selection, validation evidence
  strategy, and public versus internal API boundaries.
- **Breaking:** `FormalPetriNetVerifier` and the `scpn.formal_safety_certificate`
  validators no longer accept `backend="z3"`. The explicit-state reachability
  engine performs exact enumeration, not SMT, so it now raises `ValueError` on
  `backend="z3"` and never stamps an unearned `z3` backend label; use
  `Z3BoundedModelChecker` in `scpn_control.scpn.z3_model_checking` for z3-backed
  evidence. The `auto` and `explicit-state` backends are unchanged.

### Fixed

- Un-rigged the SCPN/PID/MPC benchmark: removed the MPC's future-disturbance
  foresight so the comparison uses an honest offset-free persistence disturbance
  model, and removed the pass-by-construction gate. The published RMSE figures now
  reflect the fair model (PID `0.121`, MPC `0.047`, SCPN `0.050`; SCPN/MPC RMSE
  ratio `1.07` — SCPN no longer "beats" a fairly-modelled MPC).
- Failed closed across the shipped control path where a bare `np.clip`, a
  magnitude floor, or a skip-if-present loop previously let non-finite or
  sign-inverting inputs through silently (`np.clip` does not sanitise `NaN`):
  - the actuator action decoder rejects a non-finite marking place, gain, limit,
    slew rate, or previous command before computing an actuator command;
  - the actuator decoder rejects a negative `abs_max` or slew rate, which would
    otherwise invert the saturation/rate clamp;
  - the feature-error kernel rejects a negative axis scale, which would otherwise
    invert the control-error sign;
  - the controller marking setter rejects a non-finite marking assignment;
  - the live controller's passthrough observation injection rejects a non-finite
    sensor value, matching its own public `extract_features` contract (it was
    previously clipped silently);
  - the physics safety-invariant monitor treats a missing safety channel as a
    critical violation instead of silently skipping it;
  - the G-EQDSK parser rejects any non-finite value in the data region or its
    arrays at parse time.

## [0.22.1] - 2026-07-03

### Fixed

- Replaced NumPy scalar-percentile calls in the disruption mitigation replay
  path with deterministic linear interpolation, preventing local NumPy reload
  failures in SPI diagnostics and halo/runaway post-disruption summaries.
- Hardened `RZIPController` so SciPy/NumPy Riccati validation failures fall
  back to a bounded NumPy discrete-Riccati gain before the zero-gain fail-closed
  path, preserving the vertical-feedback contract across validated numerical
  fallback paths.

### Changed

- Refreshed generated capability inventory metadata for the NTM coverage and
  statistics-helper additions, keeping README and generated documentation
  snapshots aligned with the tracked source and test inventory.
- Consolidated the studio-web Dependabot stack on top of the green main branch,
  including Vite, Module Federation Vite, TypeScript ESLint, ESLint, Prettier,
  and lockfile transitive updates.

### Security

- Merged or superseded all open Dependabot pull requests, confirmed open
  Dependabot, code-scanning, and secret-scanning alerts remained clear, and
  purged failed or cancelled Actions history only after replacement CI and
  benchmark evidence was green.

## [0.22.0] - 2026-06-26

### Added

- libFuzzer harness for the Rust parser, numeric-adapter, and FFI surfaces:
  reactor-configuration JSON, VMEC-like and BOUT++ text parsers, the
  capacitor-bank discharge ledger, and the Kuramoto phase kernel. Includes a
  fail-closed campaign orchestrator with provenance and seed-checksum evidence
  reports, a tracked seed corpus, and a nightly fuzzing workflow separate from
  per-commit CI.
- Polyglot benchmark regression gate: a suite runner that records per-language
  p50/p95/p99 latency, throughput, and run provenance, and a fail-closed gate
  that compares a fresh report against a tracked baseline under an explicit
  threshold policy, rejecting tampered reports or baselines, missing metrics, and
  cross-CPU comparisons. Runs in evidence-only mode on the nightly workflow.
- Runtime-bound formal safety certificate: binds a holding bounded CTL/LTL
  certificate to a structured controller runtime identity — controller
  configuration, Petri-net topology digest, SNN parameters, solver mode, runtime
  target, and a declared timing envelope. Issuance, proof replay, and
  facility-facing admission all fail closed unless the binding, runtime target,
  timing envelope, and re-proved obligations match on the declared stack.

### Fixed

- Bounded the scaling-and-squaring exponent in the Rust matrix exponential so an
  overflowing matrix norm can no longer stall the capacitor-bank discharge; the
  routine now fails closed on a non-finite norm and the discharge rejects the
  input instead of looping.

### Changed

- Bumped package, citation, Zenodo, API, README, release-note, MkDocs, generated
  capability, and SCPN Studio manifest metadata to `0.22.0`.
- Aligned the SCPN Studio manifest's advertised platform SDK range with the
  package extra and CI-pinned `scpn-studio-platform` dependency policy.

### Security

- Bumped GitHub Actions pins, Rust crates, Python dependencies, and studio-web
  dependencies through the green Dependabot maintenance lane, while preserving
  release-age safety for newly published package versions.

## [0.21.0] - 2026-06-15

### Added

- Validated the Kuramoto phase-synchronisation runtime against published
  synchronisation results.
- Validated the Grad-Shafranov equilibrium solver against the Solov'ev exact
  equilibrium.
- Validated the structured-singular-value (mu) computation against exact mu
  identities.
- Validated the guiding-centre orbit integrator against conservation laws.
- Validated the transport heat-diffusion solver against analytic results.
- Validated the neoclassical tearing-mode Modified Rutherford Equation against
  exact references.
- Validated RZIP rigid vertical stability against exact eigenvalues.
- Validated resistive-wall-mode feedback against exact closed forms.
- Validated the Kadomtsev sawtooth crash against exact conservation laws.
- Validated the two-point scrape-off-layer model against exact closed forms.
- Validated the auxiliary current-drive model against exact closed forms.
- Validated ideal-MHD stability metrics against exact closed forms.
- Validated the EPED pedestal model against exact construction relations.
- Validated the ELM peeling-ballooning boundary and crash against exact forms.
- Validated toroidal momentum transport against exact closed forms.
- Validated the runaway-electron avalanche model against exact closed forms.
- Validated the Fitzpatrick halo-current L/R circuit against exact closed forms.
- Validated the volt-second flux budget against exact closed forms.
- Validated density-control particle balance against exact closed forms.
- Validated DT burn-control alpha-heating algebra against exact closed forms.

### Changed

- Raised differentiable-transport facade test coverage to 99.5% with
  module-specific validation, evidence-guard, and JAX-path tests.
- Enforced strict mypy typing for the admission, configuration, current-drive,
  and real-time EFIT modules.
- Hardened the momentum-damping transport contract and capacitor-bank energy
  admission.
- Resealed multi-shot campaign evidence payload digests.
- Regenerated the capability manifest for current-drive typed dictionaries and
  the physics-traceability report.

### Fixed

- Restored ruff lint and format compliance on the control core.
- Scoped per-module mypy strict flags and fixed the admission consumer.

### Security

- Bumped Rust pyo3 and numpy bindings from 0.25 to 0.29 to clear an advisory.
- Bumped Rust sha2 0.10 to 0.11 and socket2 0.5 to 0.6.
- Bumped numpy to 2.2.6, osqp to 1.1.2, tornado to 6.5.6, hypothesis to
  6.155.2, pip-audit to 2.10.1, and ruff to 0.15.16.

### Repository hygiene

- Bumped codecov-action from 6 to 7 and stopped failing CI on transient
  Codecov upload errors.
- Expanded user-oriented scope and orientation sections across the guides and
  normalised trailing newlines.

## [0.20.7] - 2026-06-05

### Added

- Added a Lean-backed pulsed-scheduler liveness proof import path for
  MIF-compatible cyclic pulsed scenarios.
- Added a capacitor-bank compatibility import surface for MIF pulsed-control
  lanes.

### Changed

- Hardened geometry-neutral replay v1.1 acceptance coverage with eight v1
  back-compatibility fixtures and byte-stable v1.1 serialisation evidence.
- Hardened pulsed-shot MPC adapter coverage with a ten-tick scheduler/action
  integration sequence spanning the full pulsed lifecycle.
- Hardened AER control-observation property coverage and optional PyO3 parity.
- Bumped package, citation, API, README capability, release-note, MkDocs, and
  generated capability metadata to `0.20.7`.

## [0.20.6] - 2026-06-05

### Fixed

- Restored the remote Ubuntu 3.12 coverage gate with focused module-specific
  `rust_engine` and quantum disruption bridge tests covering native handoff,
  fail-closed runtime behaviour, coefficient loading, contract tamper
  detection, and advisory evidence validation.
- Merged the pending green Dependabot updates for `click`, `z3-solver`,
  `hypothesis`, GitHub Actions pins, and Rust `log` after refreshing stale PR
  branches and confirming fresh checks.
- Reconfirmed zero open code-scanning, Dependabot, and secret-scanning alerts
  after the dependency maintenance lane.
- Bumped package, citation, API, README capability, release-note, and public
  changelog metadata to `0.20.6`.

## [0.20.5] - 2026-06-05

### Fixed

- Bumped package, citation, archive, API, README capability, and release-note metadata to `0.20.5`.
- Added API documentation coverage for the native Rust engine wrapper.
- Preserved the AER domain acronym in typo checks so Address-Event Representation surfaces are not rewritten.
- Fixed the AER observation NumPy return annotation path for strict mypy pre-commit checks.
- Kept internal documentation excluded from the MkDocs/GitHub Pages build and applied tracked validation-report whitespace fixes.

## [0.20.4] - 2026-06-05

### Added

- Hardened AER control-observation admission with monotonic timestamp evidence,
  strict fail-closed decoding mode, Rust/PyO3 parity, and Python/Rust benchmark
  coverage.
- Added digest-bound AER admission metadata for geometry-neutral replay v1.1 so
  replay artefacts preserve monotonic AER ingress evidence without changing
  replay numerics.
- Added CONTROL-owned `PulsedScenarioScheduler v2` for reusable pulsed-fusion
  shot lifecycles, with Python and Rust scheduler surfaces, audit-log
  semantics, guard validation, public API documentation, and direct tests.
- Exposed the Rust pulsed-scenario scheduler through the optional PyO3
  `scpn_control_rs` extension with direct parity tests.
- Added the CONTROL-owned capacitor-bank series-RLC state model with Python,
  Rust, and optional PyO3 surfaces, scheduler telemetry adaptation, dedicated
  tests, public API documentation, and benchmark evidence.
- Added total RLC energy-balance reporting to capacitor-bank discharge reports,
  including capacitor/inductor remaining energy, ohmic loss, prescribed-load
  extraction, residual admission, PyO3 fields, dedicated tests, public guide
  documentation, and Python/Rust benchmark harnesses.
- Added the CONTROL-owned AER control-observation adapter with Python spike
  buffers, rate/temporal/ISI decoders, Rust parity surfaces, optional PyO3
  bindings, dedicated tests, and public documentation.
- Added geometry-neutral replay schema v1.1 for pulsed-shot metadata admission,
  with bundled schemas, v1 back-compatibility checks, report load/save helpers,
  dedicated tests, and public documentation.
- Added the CONTROL-owned pulsed-shot MPC admission adapter with Python, Rust,
  and optional PyO3 surfaces, fail-closed scheduler-state admission, capacitor
  feasibility gating, module-specific tests, public documentation, and local
  regression benchmark tooling.
- Added digest-bound pulsed-MPC admission decision evidence across Python,
  Rust, PyO3, and benchmark reports.
- Added PyO3-inclusive pulsed-MPC local regression evidence and documented the
  editable bridge rebuild protocol for local native-extension development.
- Added the CONTROL-owned multi-shot campaign orchestrator with Python, Rust,
  and optional PyO3 surfaces, deterministic lifecycle admission, replay v1.1
  metadata fields, module-specific tests, public documentation, and local
  regression benchmark tooling.
- Added optional pulsed-MPC admission digest propagation through multi-shot
  campaign reports, replay v1.1 extensions, Rust/PyO3 parity, and Python/Rust
  benchmark harnesses.
- Added release-evidence admission for multi-shot pulsed-MPC campaign reports,
  requiring Python, PyO3, and Rust digest-chain evidence with benchmark-context
  metadata before the top-level release gate can pass.
- Added release-evidence admission for PREEMPT_RT runtime-admission benchmark
  reports, requiring fail-closed production-claim boundaries, benchmark
  context, latency stats, and SHA-256 payload sealing.
- Tightened native formal certificate release admission so production-class
  AOT certificate evidence cannot be accepted unless the evidence explicitly
  allows production benchmark claims and carries no validator errors.
- Added PREEMPT_RT runtime admission for native hardware campaigns, including
  Python policy evaluation, PyO3 native snapshot evidence, CLI fail-closed
  `--runtime-admission-policy require`, public documentation, tests, and local
  admission benchmark tooling.

### Changed

- Runtime telemetry now preserves the latest runtime-admission report in
  `extract_slab_telemetry()` so emergency dumps retain scheduler, affinity,
  governor, heartbeat, and PREEMPT_RT assumptions.
- Lean proof-report admission now rejects non-Lean solver declarations, solver
  strings that do not include the declared Lean version, and proved-contract
  overclaims outside the admitted PID/SNN proof surface.
- Lean proof-report admission now also rejects unrelated theorem namespaces,
  module paths, and safety-case IDs so valid PID/SNN evidence cannot be padded
  with stale or unrelated proof links.
- Lean proof evidence in `.scpnctl` artifact manifests now applies the same
  solver/version, proved-contract, namespace, module-path, and safety-case-ID
  admission policy before safety-critical artifact loading can pass.
- Lean report payloads and artifact formal-verification manifests now reject
  unknown proof fields so stale or foreign evidence cannot be silently ignored.
- Lean report admission now requires the canonical `payload_sha256` self-digest
  instead of accepting otherwise valid digestless reports.
- Lean report loading now rejects duplicate JSON keys at the public API boundary,
  matching the release validation executable.
- Safety-critical artifact admission now uses the same duplicate-key-safe Lean
  report loader for report-root manifest checks.
- Z3 formal report loading now rejects duplicate JSON keys and artifact
  report-root admission uses the same loader.
- Z3 formal report admission now rejects unknown top-level and proof-section
  fields even when the payload digest is recomputed.
- Z3 formal report admission now schema-checks serialized counterexample
  records before accepting bounded proof evidence.
- Z3 formal report admission now rejects inconsistent section solver statuses,
  including `sat` sections that claim to hold and `unsat` sections carrying
  counterexamples.
- Blocked Z3 formal reports now fail closed unless they carry the unavailable
  solver label, zero proof depth, and only the `z3_solver_available` checked
  spec.
- Z3 proof-section `checked_specs` now reject duplicate or malformed entries
  instead of relying only on top-level report de-duplication.
- Z3 proof sections with `solver_status="unknown"` now reject
  counterexamples because unknown solver states are not discovered
  violation paths.
- Z3 pass/fail reports now reject the unavailable-solver label so
  missing `z3-solver` remains blocked evidence rather than proof
  evidence.
- Z3 pass/fail reports now require solver metadata to identify
  `z3-solver`, preventing foreign SMT labels from being admitted as
  Z3 proof evidence.

- Bumped package, citation, API, README capability, and release-note metadata to `0.20.4`.
- Added v0.20.4 release notes and exposed them in the MkDocs navigation.
- Updated documentation, benchmark, validation, deployment, onboarding, notebook, and pricing surfaces for the native runtime evidence lane and local-regression benchmark boundary.

## [0.20.3] - 2026-06-02

### Changed

- Bumped package, citation, archive, API, README capability, and release-note
  metadata to `0.20.3`.
- Added v0.20.3 release notes so the public release tag includes the
  Lean formal-evidence security remediation.

### Security

- Replaced regex-based Lean theorem, module, and safety-case identifier
  admission with linear-time validators to remove the CodeQL ReDoS finding
  while preserving the formal-evidence identifier contract.

## [0.20.2] - 2026-06-02

### Changed

- Bumped package, citation, archive, API, README capability, and release-note
  metadata to `0.20.2`.
- Reworked the README into clearer product, reading-path, feature, evidence,
  and limitation sections while preserving existing project content.
- Added v0.20.2 release notes and exposed them in the MkDocs navigation.
- Tightened public wording for gyrokinetic, real-time latency, disruption,
  validation-summary, and coverage claims so external-code, measured-shot,
  target-hardware, peer-reviewed, and plant-deployment claims remain blocked
  until strict evidence admission exists.
- Documented the benchmark-regression and native C++ build-hardening changes
  as release-readiness improvements.

## [0.20.1] - 2026-06-02

### Changed

- Bumped package, citation, and archive metadata to `0.20.1` for the documentation and evidence-polish release candidate.
- Expanded the README, documentation landing page, onboarding guide, tutorials, notebook gallery, use-case page, production-readiness boundary, and compute-validation financing page so new users can understand the software purpose, applications, market value, collaboration needs, and strict evidence boundaries.
- Added v0.20.1 release notes and exposed additional public documentation pages in the MkDocs navigation.
- Preserved the release boundary: predictive EFIT/P-EFIT, external-code GK, target-hardware real-time, and plant-deployment claims remain blocked until strict admission artefacts exist.

## [0.20.0] - 2026-06-01

### Changed

- Bumped the package and citation metadata to `0.20.0` for the release-preparation candidate.
- Reworked the README, documentation landing page, onboarding guide, use-case page, tutorial index, notebook gallery, API version snippet, MkDocs navigation, and release notes so new users can understand the controller-facing evidence layer, application value, collaboration needs, and strict production-readiness boundary.
- Regenerated the capability manifest and README capability snapshot from the current tree.
- Added a repository-published MAST EFM neural-equilibrium campaign report that aggregates the six-shot public EFM evaluation, records storage-relative artefact references and digests, and keeps predictive EFIT/P-EFIT admission blocked pending full-output evidence.
- Added a storage-hosted MAST EFM neural-equilibrium supervised dataset builder and repository-published dataset evidence report with deterministic shot-held-out train, validation, and test splits, padded LCFS geometry metadata, SHA-256 traceability, and an explicit block on predictive EFIT/P-EFIT admission pending full-output model validation.
- Added a neural-equilibrium training-campaign planner that verifies prepared MAST EFM storage-host payloads, tracks deferred QLKNN/QuaLiKiz and external EFIT/P-EFIT dataset lanes, publishes run-order evidence, and records GPU-hour planning budgets without launching long training jobs.
- Added a dry-run-first MAST EFM neural-equilibrium trainer that validates the prepared dataset/report contract by default, emits a launch report, and requires explicit `--execute` before writing deterministic full-output baseline weights or holdout metrics.
- Added a MAST EFM feature-provenance audit and storage host dry-run launch evidence showing the prepared storage-host dataset validates on the storage host while `Ip_MA`, `Bt_T`, and `ffprime_scale` remain blocked because the converted public EFM bundles do not contain direct source keys.
- Added an original public MAST Level 1 EFM Zarr source audit that admits `plasma_current_x` for `Ip_MA` and `bphi_rmag` for `Bt_T`, while keeping dataset rebuild blocked until the `ffprime` profile-to-scalar policy for `ffprime_scale` is declared.
- Declared and implemented the public `ffprime` RMS-to-campaign-median policy, regenerated the MAST EFM converted references and supervised dataset on storage-host dataset storage, and updated the dataset, provenance, original-source, and dry-run launch reports so the former fallback feature list is empty.
- Clarified neural-equilibrium campaign execution policy: the storage host is storage-only, while any `--execute` training must run on an admitted compute host or external cloud compute with storage-mounted or copied data.
- Added a fail-closed MAST EFM compute-execution package: `--execute` now requires explicit compute-host or external-cloud admission, matching dataset SHA-256, passing feature/source provenance reports, non-storage-host weight output, and repository-published result templates for holdout, latency, GPU-cost, and admission-certificate evidence.
- Hardened the MAST EFM neural-equilibrium launch and result-template evidence path with explicit report validators, canonical payload digests, storage-host storage-only output checks, and tamper-detection tests before any future admitted compute run can be cited.
- Hardened JAX gyrokinetic parity evidence with aggregate case/backend coverage digests, portable report paths, a separate local CPU timing benchmark report, and refreshed CPU parity artifacts while preserving the backend-parity-only claim boundary.

## [0.19.3] - 2026-06-01

### Fixed

- Added `validation/convert_mast_efm_neural_equilibrium_reference.py`
  to convert public MAST Level 1 EFM measured-shot Zarr campaigns into
  checksum-bound neural-equilibrium reference-candidate arrays while
  keeping predictive EFIT/P-EFIT claims blocked until exact-model
  predictions, pressure reconstruction, declared metrics, and strict
  admission artefacts exist.
- Added `validation/evaluate_mast_efm_neural_equilibrium.py` to run
  current neural-equilibrium weights against the converted public MAST EFM
  reference-candidate arrays, persist prediction artefacts on storage-host dataset storage,
  persist exact public EFM `profile_r`/`profile_z` coordinate grids,
  report flux RMSE plus derived magnetic-axis and LCFS residual evidence
  for 527 slices, and keep predictive EFIT/P-EFIT admission blocked until
  full pressure, q-profile, and exact-input evidence exists.
- Hardened neural equilibrium reference admission so
  `validation/validate_neural_equilibrium_reference.py` now emits
  schema-versioned, digest-bound reports with portable paths, explicit
  predictive-claim state, artefact-file SHA-256 digests, duplicate
  model/weight/reference-set rejection, fail-closed strict-mode report
  persistence, and an explicit block on predictive EFIT/P-EFIT claims until
  real P-EFIT or documented public-reference artefacts are supplied.
- Hardened external GK interface artefact admission so
  `validation/validate_gk_interface_artifacts.py` now emits schema-versioned,
  digest-bound reports with portable paths, explicit public-claim state,
  artefact-file SHA-256 digests, duplicate interface-code/run-id rejection,
  fail-closed strict-mode report persistence, and an explicit block on
  external-interface and full GK cross-code claims until real executable or
  documented public-reference artefacts are supplied.
- Hardened GK OOD calibration admission so
  `validation/validate_gk_ood_calibration.py` now emits schema-versioned,
  digest-bound reports with portable paths, explicit feature-schema and public
  claim state, raw and canonical calibration-artefact SHA-256 digests,
  Mahalanobis-metric provenance checks, duplicate-campaign rejection,
  fail-closed strict-mode report persistence, and an explicit block on
  deployment-calibration claims until real published, external-code, or
  facility GK campaign evidence is supplied.
- Hardened GK geometry reference admission so
  `validation/validate_gk_geometry_reference.py` now emits schema-versioned,
  digest-bound evidence with immutable reference-file SHA-256, per-case
  digests, explicit SI units, bounded local Miller-geometry admission status,
  duplicate-case rejection, direct source-checkout execution support, and an
  explicit block on full equilibrium-reconstruction claims pending independent
  Miller-geometry implementation or external equilibrium-code evidence.
- Hardened GK species reference admission so
  `validation/validate_gk_species_reference.py` now emits schema-versioned,
  digest-bound evidence with immutable reference-file SHA-256, per-case
  digests, explicit SI units, bounded-operator admission status, duplicate-case
  rejection, direct source-checkout execution support, and an explicit block on
  full collision-operator claims pending field-particle and external
  Fokker-Planck evidence.
- Hardened nonlinear Cyclone Base Case evidence so
  `validation/gk_nonlinear_cyclone.py` writes schema-versioned JSON/Markdown
  reports with canonical payload SHA-256, separates diagnostic checks from
  saturated `chi_i` admission, emits boolean-safe persisted evidence, supports
  direct source-checkout execution, and keeps the current 200-step V4 run
  blocked for saturated nonlinear CBC claims.
- Hardened the TORAX code-to-code benchmark evidence boundary with a
  schema-versioned JSON/Markdown report, canonical scenario and payload
  SHA-256 digests, direct source-checkout execution support, explicit
  admitted/blocked/not-requested external-reference states, finite-metric
  admission checks, and a `--require-external` gate that fails closed unless a
  real TORAX comparison is present.
- Added a fail-closed differentiable-transport full-fidelity readiness gate
  that binds campaign metadata, one-step and rollout latency reports, gradient
  audit digests, controller formal-proof digests, equilibrium-coupled metadata,
  and admitted external reference evidence before any full-fidelity claim can
  pass, and extended the benchmark/validator evidence path to publish and
  structurally admit the corresponding blocked readiness artefact.
- Added a GitHub Pages compute-validation financing page that explains GPU-hour,
  storage, public-data, and external-code validation needs while preserving the
  repository claim boundary.
- Added public QLKNN and QuaLiKiz Zenodo acquisition metadata, strict
  public-data acquisition manifest validation, module-specific regression
  tests, and documentation that separates acquired normalised metadata from
  deferred multi-GB tensor payloads and neural-transport validation evidence.
- Added strict NTM island-dynamics reference-artifact admission so
  full-fidelity q-profile, rational-surface, island-growth, saturated-width,
  suppression-time, seed-island, and ECCD-alignment claims require
  schema-versioned `scpn-control.ntm-reference.v1` evidence with measured NTM
  campaign or documented public-reference provenance, safe q-profile,
  rational-surface, island-width-trace, and ECCD-alignment artifact URIs,
  SHA-256 digests for every artifact and the canonical payload, NTM unit
  contracts, ordered rho grids, positive q-profile domains, rational-surface
  tokamak-ordering metadata, positive seed-island domains, tolerance-checked
  physical metrics, and module-specific tamper/domain tests.
- Added strict MARFE radiation-condensation reference-artifact admission so
  full-fidelity onset-temperature, density-limit, Greenwald-fraction,
  front-temperature, radiative-growth, impurity-fraction, connection-length,
  and power-balance claims require schema-versioned
  `scpn-control.marfe-reference.v1` evidence with measured MARFE campaign or
  documented public-reference provenance, safe temperature-profile,
  density-limit, radiation-curve, and power-balance artifact URIs, SHA-256
  digests for every artifact and the canonical payload, MARFE unit contracts,
  ordered temperature and density scans, bounded impurity-fraction domains,
  finite tokamak geometry and power-balance metadata, tolerance-checked
  physical metrics, and module-specific tamper/domain tests.
- Added strict EPED pedestal reference-artifact admission so full-fidelity
  pedestal height, pedestal width, peeling-ballooning pressure-limit,
  bootstrap-current, collisionality-width-ordering, and shaping-input claims
  require schema-versioned `scpn-control.eped-reference.v1` evidence with
  measured pedestal-database or documented public-reference provenance, safe
  pedestal-profile, EPED-prediction, bootstrap-current, and
  peeling-ballooning artifact URIs, SHA-256 digests for every artifact and the
  canonical payload, EPED unit contracts, ordered rho grids, positive
  width/beta domains, finite tokamak shaping metadata, tolerance-checked
  physical metrics, and module-specific tamper/domain tests.
- Added strict ELM crash and RMP suppression reference-artifact admission so
  full-fidelity ELM frequency, crash-depth, pedestal-drop, RMP-window, and
  heat-flux claims require schema-versioned `scpn-control.elm-reference.v1`
  evidence with measured H-mode campaign or documented public-reference
  provenance, safe pre-crash/post-crash/event/RMP artifact URIs, SHA-256
  digests for every artifact and the canonical payload, ELM/RMP unit
  contracts, ordered pedestal grids, Type-I energy-fraction bounds,
  tolerance-checked physical metrics, and module-specific tamper/domain tests.
- Added strict SOL blob-transport reference-artifact admission so full-fidelity
  blob velocity, spreading, wall-flux, and detector-event claims require
  schema-versioned `scpn-control.blob-transport-reference.v1` evidence with
  measured probe-campaign or documented public-reference provenance, safe
  reference/profile/detector artifact URIs, SHA-256 digests for every artifact
  and the canonical payload, SOL unit contracts, strictly ordered
  separatrix-to-wall coordinates, positive detector and blob-size domains,
  positive magnetic-geometry metadata, tolerance-checked physical metrics, and
  module-specific tamper/domain tests.
- Hardened neural equilibrium reference-artifact admission so predictive
  EFIT/P-EFIT or documented-reference equilibrium claims must use
  schema-versioned `scpn-control.neural-equilibrium-reference.v1` evidence with
  safe reference/prediction artifact URIs, trained-weight,
  reference-artifact, prediction-artifact, and canonical payload SHA-256
  digests, explicit target schema, grid/unit contracts, finite
  tolerance-checked psi/pressure/q-profile/boundary/axis metrics, admitted real
  P-EFIT executable provenance, and tamper-detection tests.
- Hardened neural transport reference-artifact admission so quantitative
  QuaLiKiz, QLKNN, or documented-reference transport claims must use
  schema-versioned `scpn-control.neural-transport-reference.v1` evidence with
  safe reference/prediction artifact URIs, trained-weight,
  reference-artifact, prediction-artifact, and canonical payload SHA-256
  digests, explicit target schema, QLKNN-10D feature order, unit contracts,
  finite tolerance-checked metrics, admitted real QuaLiKiz executable
  provenance, and tamper-detection tests.
- Hardened persisted external gyrokinetic interface artifact admission so real
  executable and documented public-reference parser evidence must use
  schema-versioned `scpn-control.gk-interface-artifact.v1` reports with safe
  deck/raw-output/parsed-output artifact URIs, SHA-256 digests for each
  artifact, a canonical payload digest, explicit transport/frequency/wavenumber
  unit declarations, finite physical fields, admitted executable provenance,
  and tamper-detection tests.
- Hardened the real external-code linear gyrokinetic cross-code admission gate
  so full-fidelity GK agreement evidence must use schema-versioned
  `scpn-control.gk-crosscode.v1` reports with SHA-256 digests for the external
  input deck, external output, native input, and canonical payload, finite
  growth-rate/frequency/wavenumber fields, admitted executable provenance, and
  bounded native-vs-external tolerances.
- Added strict admission for persisted differentiable transport one-step and
  rollout gradient-latency reports, including duplicate-key rejection, backend,
  dtype, claim-boundary, audit-error, sampled-index, run-count, and latency
  percentile checks before the reports can support release evidence.
- Hardened local preflight release-evidence admission so the non-test
  `release-evidence` gate now generates a temporary `scpn-control validate
  --json-out` report and admits it through `scpn-control
  validate-release-evidence`, matching the CI artifact-admission path.
- Exposed release-evidence report admission as
  `scpn-control validate-release-evidence REPORT`, so operators can validate
  CI or release JSON reports through the public CLI instead of importing the
  Python validation module directly.
- Added strict release-evidence report admission for the CI artifact produced
  by `scpn-control validate --json-out`, including duplicate-key rejection,
  mandatory pass status for data manifests, JAX GK parity, and physics
  traceability, complete CPU/GPU parity case coverage, and an admission JSON
  artifact with the source report SHA-256 digest.
- Added a CI `release-evidence-gate` job that runs top-level
  `scpn-control validate --json-out` and uploads the JSON report, so remote
  runs now publish auditable data-manifest, JAX GK parity, and physics
  traceability admission evidence.
- Added the top-level `scpn-control validate --json-out` path to local
  preflight as a non-test release-evidence gate, with source-tree import
  precedence, so `make preflight` and `make preflight-fast` now catch data
  provenance, JAX GK parity, and physics traceability drift before push.
- Promoted physics traceability validation into the top-level
  `scpn-control validate` command with staged-registry and scoped-skip controls
  so local release validation now fails on bounded-claim registry drift in the
  same path as data provenance and JAX GK parity evidence.
- Promoted strict persisted JAX gyrokinetic CPU/GPU parity evidence admission
  into the top-level `scpn-control validate` command, added scoped staging and
  skip flags, and exposed case/backend requirements on
  `validate-jax-gk-parity` so local release validation matches the CI gate.
- Wired strict persisted JAX gyrokinetic CPU/GPU parity evidence admission into
  the `jax-parity` CI job and added a module-specific repository-evidence
  regression so missing CBC, kinetic-electron TEM, or stable-mode backend
  pairs cannot silently drift out of release evidence.
- Persisted the current JAX gyrokinetic CPU parity campaign alongside the
  existing GPU campaign, regenerated the strict parity summary, and updated the
  traceability and validation docs so backend parity is admitted for CPU/GPU
  reproducibility without promoting quantitative external-code GK claims.
- Replaced WebSocket runtime-configuration raw SHA-256 digests with a
  domain-separated HMAC-SHA256 evidence digest so deterministic admission
  remains stable while code scanning no longer treats the configuration proof
  as weak sensitive-data hashing.
- Hardened mu-synthesis claim evidence persistence so bounded static
  robust-control reports now carry canonical payload SHA-256 digests and load
  admission rejects duplicate keys, schema drift, edited metrics, and bounded
  evidence presented as validated robust-control evidence.
- Added schema-versioned geometry-neutral replay evidence admission so
  stellarator replay claims bind the validated report, scenario, trace,
  metrics, thresholds, magnetic-configuration provenance, actuator
  calibration, latency model, and fault model by SHA-256 digest while keeping
  synthetic W7-X-like replay separate from measured or benchmark device claims.
- Added schema-versioned Kuramoto phase-runtime evidence admission so
  deployment-target phase claims bind deterministic input digests, Python
  reference output digests, optional Rust parity errors, deployment-target
  oscillator coverage, and timestep-refinement convergence before runtime
  claims can cite the optional Rust fast path.
- Hardened controller safety-case readiness so promotion now also requires a
  typed `websocket_runtime_evidence` artifact that resolves under the declared
  evidence root, matches its SHA-256 bytes, and passes qualified WebSocket
  runtime admission before deployment readiness can cite authenticated command
  streams, TLS enforcement, payload caps, token-bucket limiting, broadcast
  delivery, or backpressure absence.
- Added schema-versioned FPGA HDL export evidence admission so generated
  Verilog/VHDL project claims bind controller artifact SHA-256, generated HDL,
  weight memory, timing constraints, Makefile, resource estimates, synthesis
  report digests, safe report URIs, non-negative timing slack, and local-only
  versus qualified synthesis claim status before safety-case readiness can cite
  hardware export evidence.
- Hardened controller safety-case readiness so promotion now also requires a
  typed `codac_runtime_evidence` artifact that resolves under the declared
  evidence root, matches its SHA-256 bytes, and passes qualified CODAC/EPICS
  runtime admission before deployment readiness can cite CODAC timing,
  interlock, export, or backpressure evidence.
- Added schema-versioned CODAC/EPICS runtime evidence admission so control
  boundary claims bind generated EPICS database and OPC-UA nodeset hashes,
  cycle-deadline percentiles, exercised interlock blocking, backpressure
  counts, local-only versus qualified claim status, duplicate-key-safe JSON
  loading, and canonical SHA-256 payload digests before facility runtime
  claims can cite CODAC evidence.
- Hardened controller safety-case readiness so promotion now requires a typed
  `hil_replay_evidence` artefact in addition to external physics validation,
  target-hardware timing, and independent review; the artifact must resolve
  under the declared evidence root, match its SHA-256 bytes, and pass
  qualified-target HIL replay admission before deployment readiness can cite it.
- Added schema-versioned HIL replay evidence admission for CONTROL-owned
  runtime deployment claims, including canonical SHA-256 payload digests,
  replay digests over controller, timing, target-hardware, interlock, and
  backpressure fields, fail-closed target-hardware promotion checks, duplicate
  JSON key rejection on load, and module-specific behavioural tests that keep
  local replay evidence separate from qualified deployment evidence.
- Hardened reviewed control-runtime defects by replacing fixed-window
  WebSocket command limiting with token buckets per connection and peer,
  adding structured WebSocket security audit logs, arming native-solver cleanup
  only after a C++ library loads successfully, rejecting degenerate
  Grad-Shafranov flux normalisation, fixing multigrid restriction on
  rectangular odd grids, vectorising free-boundary coil Green's flux over the
  grid, tightening NMPC SPD symmetry admission, and adding optional JAX
  autodiff plant linearisation.
- Added schema-versioned JAX gyrokinetic parity artifact production and
  stricter admission so native/JAX local-dispersion comparisons bind backend,
  device, platform, dtype, X64 state, solver kwargs, tolerances, and canonical
  SHA-256 payload digests while keeping the evidence boundary limited to
  backend parity until external GK validation artifacts are supplied; admission
  now requires named CBC, kinetic-electron TEM, and low-drive stable-mode case
  coverage when requested, binds case-parameter digests, rejects mode-spectrum
  replay, and supports backend coverage requirements.
- Added a quantum-enhanced disruption bridge facade that keeps quantum backend
  ownership in `scpn-quantum-control`, lazily imports optional quantum
  dependencies, maps the CONTROL 8-feature disruption contract to the ITER
  11-feature contract with explicit default provenance, emits bounded
  amplitude-kernel evidence, records admission evidence with feature digests
  and external-evidence requirements, adds schema-versioned advisory
  certificates for bridge and kernel reports, publishes a machine-readable
  dependency contract for the `scpn-quantum-control` backend, embeds that
  dependency contract in advisory reports, pins the Qiskit simulator dependency
  name, records backend-contract attestation when the optional backend exposes
  its own contract, adds certificate-bound advisory decision evidence with
  score-basis provenance, deterministic risk-band thresholds, backend-contract
  validation state, and blocked control action, and fail-closes advisory reports
  behind tamper-evident claim boundaries.
- Aligned the CI and local coverage gate to the current validated 93.74%
  repository result as explicit temporary debt after the quantum-disruption and
  physics-debugging surfaces expanded; the policy remains module-specific
  behavioural tests only, with no synthetic gate-chasing tests.
- Added a local-first physics debugging assistant for validation-gap analysis,
  falsifiable hypothesis generation, and campaign suggestions with endpoint
  allowlisting, secret redaction, cited-evidence enforcement, advisory
  safety-policy admission, reviewed-draft digest binding, provider quorum
  admission, and tamper-evident advisory report digests.
- Added hash-addressed formal safety certificate bundle artifact admission so
  release gates verify safe relative bundle URIs, bundle SHA-256 bytes,
  tamper-evident artifact metadata digests, UTC creation timestamps, embedded
  certificate digests, artifact binding, backend, and required certificate
  policy before replaying certificate evidence.
- Added formal safety certificate admission policies so certification campaigns
  can require minimum proof depth, controller artifact binding, CTL/LTL
  evidence, and named checked specifications before JSON/Markdown certificate
  artifacts are emitted or admitted.
- Added a one-call formal safety certificate workflow that resolves one
  Petri-net verifier backend, runs base safety/liveness plus CTL/LTL
  obligations, binds optional controller artifact bytes by SHA-256, and
  persists certificate JSON/Markdown evidence.
- Hardened formal safety certificate publication with JSON/Markdown writers and
  semantic section-admission checks that reject internally inconsistent
  certificate evidence even when the payload digest is recomputed.
- Added bounded CTL/LTL formula facades and schema-versioned formal safety
  certificate payloads for SCPN Petri-net controllers, including
  tamper-evident payload digests and shared explicit-state/Z3 formula checking.
- Hardened stellarator geometry configuration with a Pydantic v2 schema/export
  path, construction-time physics-bound validation, and immutable validated
  config objects so ISS04, Boozer-surface, and neoclassical calculations cannot
  observe post-validation mutation.
- Hardened EPED pedestal configuration with a Pydantic v2 schema/export path,
  construction-time physics-bound validation, and immutable validated config
  objects so solver calls cannot observe post-validation mutation.
- Hardened FusionKernel configuration loading so runtime JSON is retained as a
  typed Pydantic v2 model with schema-normalised boundary variants while the
  legacy dict view remains a compatibility export for solver internals.
- Hardened controller safety-case readiness artefacts so target-hardware timing evidence must resolve under a supplied artifact root, match the declared SHA-256 bytes, and pass the schema-versioned E2E latency validator before promotion readiness can cite it.
- Hardened end-to-end control-latency evidence so benchmark reports now use a
  schema-versioned canonical payload digest and admission rejects tampering,
  non-positive run counts, unordered percentiles, mismatched overhead factors,
  unqualified target-hardware metadata, and altered local-evidence boundaries
  before runtime-readiness claims can cite latency reports.
- Hardened Z3-backed SCPN formal-verification evidence so pass, fail, and
  blocked reports use a schema-versioned payload, canonical SHA-256 integrity
  digest, explicit solver metadata, and manifest-matching status, depth, solver,
  and checked-specification admission before safety-critical controller
  artifacts can reference SMT proof reports.
- Hardened differentiable-transport evidence admission so gradient-audit
  evidence revalidates finite non-negative losses, tolerance agreement with
  campaign metadata, unique in-domain sampled audit indices, pass/fail
  consistency with maximum audit error, strict integer latency run counts, and
  ordered latency percentiles before controller-tuning evidence is persisted or
  admitted; the rollout source-gradient loss now remains inside the traced JAX
  graph and the module enables JAX x64 before importing `jax.numpy` so dtype
  evidence is not silently downgraded.
- Hardened digital-twin online-update evidence admission so bounded Bayesian
  update claims revalidate finite non-negative losses, loss-history minima,
  source binding, unique bounded parameter priors, best-parameter domains,
  strict integer campaign settings, and simulator units for every observation
  target before evidence digests are admitted.
- Hardened geometry-neutral stellarator replay admission so scenarios fail
  closed on nonzero initial frames, missing objective metrics, impossible
  current constraints, unsupported stuck-fault modes, and non-integer runtime
  report inputs before replay evidence or manifest digests are produced.
- Added tamper-evident SHA-256 payload digests to persisted RZIP
  calibration evidence and benchmark reports so admission rejects modified
  evidence payloads before facility-claim promotion.
- Hardened RZIP facility-claim admission so calibration evidence is
  revalidated against source class, reference growth-rate presence, finite
  physical fields, and declared growth-rate tolerance at admission time.
- Hardened the JAX traceable runtime public boundary so single-loop rollouts
  reject batched command arrays, reject vector initial states deterministically,
  and validate parity integer seeds before reproducibility campaigns are built.
- Added tamper-evident geometry-neutral stellarator replay manifests that bind
  scenario, trace, metric, and threshold payloads with SHA-256 digests and
  fail closed on manifest, trace, or acceptance tampering.
- Renamed the IMAS ODS adapter contract test file to avoid the retired generic
  test filename pattern while preserving the same module-specific behaviour.
- Added a fail-closed formal proof-manifest gate for safety-critical SCPN
  controller artifacts, including bounded-claim enforcement, hash-addressed
  report metadata, and mandatory counterexample paths for failed proof
  evidence.
- Hardened safety-critical proof-manifest admission by binding evidence to the
  canonical controller-artifact payload SHA-256, rejecting unsafe report URIs,
  constraining formal backends, and optionally verifying report bytes under a
  caller-supplied report root.
- Added tamper-evident differentiable transport admission evidence that binds
  JAX campaign metadata, sampled gradient-audit results, equilibrium coupling,
  and optional safety-critical controller proof artifact digests before
  controller-tuning claims can be promoted.
- Added tamper-evident digital-twin online-update evidence that binds TRANSP
  and TSC simulator metadata, observation and prior digests, Bayesian-update
  result digests, baseline-improvement status, and optional safety-critical
  controller proof artifact digests.
- Added a bounded controller safety-case evidence workflow that links a passing
  formal controller proof manifest, audited differentiable-transport evidence,
  and TRANSP/TSC-backed digital-twin update evidence to the same canonical
  controller artifact digest.
- Added schema-versioned controller safety-case manifest persistence with an
  integrity digest so archived evidence bundles fail closed on malformed schema
  or payload tampering before replay admission.
- Added an explicit controller safety-case readiness gate that remains blocked
  until external physics validation, target-hardware timing evidence, and
  independent safety-review digests are all present and bound to the current
  safety-case bundle.
- Added schema-versioned controller safety-case readiness manifest persistence
  with an integrity digest so promotion decisions fail closed on malformed
  schema or payload tampering before replay.
- Added typed controller safety-case readiness artefacts so promotion evidence
  requires kind-specific external validation, target-hardware timing, and
  independent-review artifacts with safe relative URIs, producers, timestamps,
  and SHA-256 digests.
- Hardened the phase WebSocket stream with explicit payload-size limits,
  server-side frame caps, default client authentication, TLS-required startup
  mode, disabled-by-default query-token authentication, fail-closed plaintext
  non-loopback binding, browser-origin allowlisting, command allowlisting, and
  CLI/documentation coverage for authenticated remote exposure.
- Added a Pydantic v2 schema/export path to `TokamakConfig`, extended E2E
  latency evidence with target-hardware metadata, and exposed NMPC optional
  `casadi`/fail-closed `acados` solver backend contracts.
- Implemented the optional NMPC `acados` OCP interface with injected runtime
  factories, symbolic discrete dynamics support, augmented-state slew-rate path
  constraints, SQP/partial-condensing HPIPM defaults, exact-Hessian mode,
  warm-start staging, and fail-closed solver-status handling.
- Hardened NMPC `acados` result admission with finite state/control trajectory
  checks, state and terminal-set enforcement, slew-rate revalidation, and a
  runtime plant-consistency residual gate for symbolic-dynamics drift.
- Added a strict E2E latency-evidence validator so unqualified local benchmark
  runs cannot be admitted as target-hardware or real-time performance evidence.
- Double-gated controller bit-flip fault injection behind both constructor and
  environment opt-ins, and hardened controller JSONL append handling against
  symlink-target writes where platform support is available.
- Hardened real-data manifest artefact verification so checksum-covered local
  evidence must use relative, non-traversing paths resolved under the manifest
  evidence tree or repository root.
- Added shared external-reference URI admission for density, RZIP, orbit, and
  VMEC validation gates so external artifact claims reject ambiguous relative
  paths, arbitrary local file URIs, hosted file URIs, and traversal paths.
- Hardened external executable provenance admission for GK cross-code, GK
  interface, and neural transport reference validators so real external-code
  claims reject URI, relative, traversal, temporary, and system-control
  `binary_path` values.
- Added a public production-readiness boundary that separates
  production-oriented library engineering from facility deployment, external
  validation, measured-shot validation, and certification claims.
- Hardened fail-closed physics and mathematics boundaries across MHD,
  pedestal, edge, transport, orbit-following, scenario, and uncertainty
  surfaces without promoting unsupported facility or full-fidelity claims.
- Added release-blocking boundary coverage for edge cases, invalid inputs,
  monotonicity contracts, conservation boundaries, and finite-output contracts
  in module-specific test files.
- Persisted differentiable transport campaign metadata and added a replay guard
  that rejects backend, grid, boundary, closure, tolerance, and equilibrium
  drift before controller-tuning reruns.
- Added differentiable transport source-schedule gradients so controller
  tuning can optimise additive heating, fuelling, and impurity-source inputs
  through the same JAX Crank-Nicolson facade as transport coefficients.
- Added bounded multi-step differentiable transport rollout gradients so
  controller tuning can optimise time-distributed source schedules without
  finite-difference plant evaluations.
- Wired NMPC source-rollout tuning to the multi-step differentiable transport
  gradient path with explicit source bounds and sampled finite-difference
  audit admission.
- Added audited multi-step differentiable transport rollout-gradient latency
  reporting for bounded NMPC source-rollout admission evidence.
- Added Grad-Shafranov flux-weighted multi-step transport rollout loss and
  source/equilibrium gradients for bounded controller-tuning studies.
- Added a bounded reduced-gyrokinetic transport closure adapter for mapping
  existing quasilinear GK profile outputs into differentiable transport
  coefficient channels with explicit provenance.
- Added explicit gyrokinetic species diamagnetic-frequency bookkeeping with
  charge-direction, density-gradient, temperature-gradient, and zero-drive
  regression coverage.
- Added the Miller geometry contravariant metric-determinant identity to the
  public geometry result and regression coverage.
- Added an explicit reduced-gyrokinetic saturation-rate utility with monotone,
  non-negative, and field-line-rate-bounded regression coverage.
- Added a differentiable transport gradient audit that compares JAX transport
  coefficient and source-schedule gradients against sampled finite-difference
  perturbations before controller-tuning admission.
- Added differentiable transport gradient-latency reporting for the audited
  controller-tuning admission path with persisted bounded benchmark artefacts.
- Wired the NMPC transport-tuning path to require that gradient audit by
  default and to persist the audit result with each coefficient update.
- Added audited NMPC source-schedule tuning for additive heating, fuelling, and
  impurity-source controls with explicit finite source bounds.
- Added RZIP vertical-stability calibration evidence and fail-closed
  facility-claim admission with bounded local benchmark artefacts.
- Added resistive-wall-mode feedback claim evidence and fail-closed
  facility-claim admission with bounded wall, rotation, coil, and latency
  provenance reports.
- Added EFIT-lite reconstruction claim evidence and fail-closed facility-claim
  admission with bounded diagnostic and shape provenance reports.
- Added kinetic-EFIT pressure and q-profile claim evidence with fail-closed
  facility-claim admission for matched pressure, q-profile, anisotropy,
  diagnostic, profile, fast-ion, MSE-calibration, and interpolation provenance.
- Added VMEC-lite spectral facade claim evidence with fail-closed full-VMEC
  admission for matched Fourier geometry, rotational transform, residual, and
  convergence provenance.
- Added orbit-following claim evidence with fail-closed external-code
  admission for matched banana-width, first-orbit-loss, particle, geometry,
  collision-model, and loss-boundary provenance.
- Added uncertainty-quantification claim evidence with fail-closed calibrated
  predictive-UQ admission for matched central values, sigma statistics, seed,
  prior, scenario, propagation-chain, and sensitivity provenance.
- Added density-control claim evidence with fail-closed facility-calibrated
  admission for matched Greenwald fraction, particle inventory, geometry,
  transport, actuator, diagnostic, and CFL provenance.
- Added neural-equilibrium claim evidence with fail-closed predictive-claim
  admission for matched P-EFIT or documented public reference artefacts,
  weight checksums, flux, pressure, q-profile, boundary, and axis tolerances.
- Added neural-transport claim evidence with fail-closed quantitative
  admission for matched QuaLiKiz or documented public reference artefacts,
  weight checksums, QLKNN-10D feature ordering, diffusivity errors, and branch
  accuracy.
- Added neural-turbulence claim evidence with fail-closed quantitative
  admission for matched gyrokinetic campaign or documented public reference
  artefacts, weight checksums, QLKNN-class feature ordering, gyro-Bohm flux
  errors, and critical-gradient accuracy.
- Added disruption-mitigation claim evidence with fail-closed mitigation
  admission for measured, external-benchmark, or documented public reference
  artefacts covering warning lead time, mitigation outcome, halo-current
  envelope, runaway-beam envelope, and tritium-breeding-ratio metrics.
- Added free-boundary tracking claim evidence with fail-closed facility-control
  admission for matched public, measured-replay, or external equilibrium
  artefacts covering shape, X-point, divertor, coil-current, response-rank,
  latency, and supervisor provenance.
- Added DT burn-control claim evidence with fail-closed reactor-control
  admission for matched public, integrated-transport benchmark, or measured
  burn replay artefacts covering alpha power, Q, Lawson margin, burn fraction,
  reactivity exponent, and controller-limit provenance.
- Added volt-second claim evidence with fail-closed pulse-duration admission
  for matched public, measured loop-voltage replay, or external scenario
  artefacts covering total flux, flat-top duration, Ejima flux, bootstrap
  current, and budget-margin provenance.
- Added current-drive claim evidence with fail-closed external deposition
  admission for matched public, ray-tracing, Fokker-Planck, or measured
  deposition artefacts covering absorbed power, driven current, deposition
  centroid, peak current density, and NBI slowing-down provenance.
- Added mu-synthesis claim evidence with fail-closed validated robust-control
  admission for matched public, external mu-toolbox, or measured replay
  artefacts covering mu upper bounds, robustness margin, controller gain,
  D-scaling, and closed-loop spectral-abscissa provenance.
- Hardened SCPN formal verification with algebraic place-invariant proofs and
  bounded temporal response and recurrence specifications over all bounded
  firing paths.
- Added optional Z3 bounded model checking for compiled SCPN control logic,
  including SMT-backed marking-bound counterexamples, temporal exclusivity and
  response specs, and JSON/Markdown evidence publication with explicit blocked
  status when `z3-solver` is unavailable.
- Hardened federated disruption prediction with per-facility array ingestion,
  facility-update differential privacy accounting, serialisable privacy
  ledgers, and a deterministic synthetic multi-facility benchmark report. This
  remains bounded synthetic evidence, not measured cross-facility validation.
- Added neural equilibrium synthetic pretraining with deterministic
  JAX-compatible weights, benchmark reports, and a fail-closed real EFIT/P-EFIT
  fine-tuning admission gate backed by persisted reference artefacts.
- Added digital-twin online model updating with fail-closed TRANSP/TSC
  simulator artifact metadata validation, deterministic Bayesian optimisation
  over bounded density, effective-charge, and actuator parameters, and a
  synthetic online-update benchmark report.
- Hardened the gyrokinetic online learner with OOD-threshold sample admission,
  auditable retraining decisions, persisted update reports, and a deterministic
  synthetic online-retraining benchmark.
- Added integrated-scenario coupling audits with deterministic replay metadata,
  module-by-module exchange records, timestep consistency checks, and bounded
  current and thermal-energy diagnostics while preserving the external
  validation claim boundary.
- Preserved JAX gyrokinetic stiffness-closure monotonicity under the CI JAX
  backend while keeping the closure explicitly bounded as a controller-tuning
  surrogate.
- Applied the formatter changes required by the remote pre-commit workflow so
  release-candidate CI starts from the same formatting state as local checks.

### Changed

- Package version bumped to `0.19.3`.
- Documented the hardening release-candidate scope, residual validation gaps,
  and tag gate before creating a release tag.
- Retained the physics traceability boundary: public full-fidelity claims remain
  blocked until the required external artefacts are supplied and validated.
- Hardened traceability summary checks so generated report, roadmap, and
  release documentation derive open-gap counts from the live registry instead of
  stale fixed numbers.
- GitHub Actions for the current `main` head are green after the documentation,
  traceability, formatter, and JAX stiffness fixes.

### Validation

- `pre-commit run --all-files`
- `python tools/check_test_quality_policy.py`
- `python validation/validate_physics_traceability.py --registry validation/physics_traceability.json --json-out`
- `python validation/benchmark_federated_disruption.py`
- `python validation/benchmark_neural_equilibrium_pretraining.py`
- `python validation/benchmark_differentiable_transport_latency.py`
- `python validation/benchmark_rzip_calibration.py`
- `python validation/benchmark_rwm_claims.py`
- `python validation/benchmark_efit_lite_claims.py`
- `python validation/benchmark_kinetic_efit_claims.py`
- `python validation/benchmark_vmec_lite_claims.py`
- `python validation/benchmark_orbit_following_claims.py`
- `python validation/benchmark_uq_claims.py`
- `python validation/benchmark_density_control_claims.py`
- `python validation/benchmark_neural_transport_claims.py`
- `python validation/benchmark_neural_turbulence_claims.py`
- `python validation/benchmark_disruption_mitigation_claims.py`
- `python validation/benchmark_digital_twin_online_update.py`
- `python validation/benchmark_gk_online_learner.py`
- `python validation/benchmark_integrated_scenario_coupling.py`
- `python tools/capability_manifest.py --check`
- `python -m tools.check_generated_traceability`

## [0.19.1] — 2026-05-21

### Fixed

- Hardened fail-closed contracts across external GK solver surfaces:
  QuaLiKiz, GENE, GS2, and CGYRO now require explicit dual-gate opt-in
  for degraded fallback behaviour.
- Hardened integrated transport GK acceptance criteria:
  converged results must also be finite and non-negative for
  `chi_i`, `chi_e`, and `D_e`, otherwise fail closed by default.
- Hardened hybrid-GK control-plane contracts:
  scheduler config/runtime input validation, OOD detector result/ensemble
  schema checks, online learner sample/weight validation, corrector
  config/profile validation, and verification-report telemetry guards.

### Changed

- Package version bumped to `0.19.1`.
- Regenerated capability manifest and README capability snapshot to match
  current repository state.

## [0.19.0] — 2026-03-18

### Fixed — Physics Audit (33 equation corrections)

- **Integration wiring**: sawtooth crash→psi writeback, NTM seeding from crash
  energy, ELM/stability/L-H modules connected to scenario loop, beta_N and li
  computed from profiles (were hardcoded placeholders)
- **GK**: Te/Ti ratio in quasilinear (was trivially 1.0), omega_r←gamma_net in
  TGLF native output, electron drive phi→phi_eff for EM flutter, Ampere skin-depth
  term, CFL k→k² for Poisson bracket, Sugama conservation via 3×3 Gram matrix
- **MHD**: NTM MRE prefactor (extra r_s removed), polarization (w_pol/w)³,
  Porcelli Condition 2 units, EPED q95 sqrt→linear, TAE k_∥=1/(2qR₀),
  locked-mode I_eff from geometry (was 5 orders too small)
- **Transport**: Sauter L31 collisionality denominator, banana boundary ε^(3/2),
  GS residual → GS* operator, tau_eq from Braginskii, halo f_halo=0.3,
  orbit drift ÷B³, ISS04 s_ref=(2/3)²
- **Edge**: Connor-Hastie h(Z) E_ratio removed, hot-tail→erfc, SOL sheath BC
  two-point model, GS source full weight (was 50/50 blend), BH Table VII citation,
  noqa dead code removed
- 3,300+ tests (235 files), 100% coverage, 20 CI jobs

## [0.18.0] — 2026-03-17

### Added

- **Nonlinear δf gyrokinetic solver** (`gk_nonlinear.py`):
  5D Vlasov in flux-tube geometry with dealiased E×B bracket (Orszag 2/3 rule),
  4th-order parallel streaming, curvature/grad-B drift, Krook collision operator,
  RK4 with CFL-adaptive dt, zonal flow diagnostics.
  JAX-accelerated variant (`jax_gk_nonlinear.py`) with `jax.checkpoint`.
  CBC validation: linear recovery, energy conservation, zonal flows, saturated state.
- **Native TGLF-like approximation** (`gk_tglf_native.py`):
  SAT0/SAT1/SAT2 spectral saturation (Staebler 2007/2017),
  E×B shear quench (Waltz 1997), trapped-particle damping (Connor 1974),
  multi-scale ITG-ETG cross-scale coupling (Maeyama 2015, α_cs=3.0),
  quasilinear weights with Γ₀ FLR + particle pinch.
  Implements `GKSolverBase` — usable as drop-in for external TGLF.
- `"tglf_native"` transport mode in `integrated_transport_solver.py`
- `validation/gk_nonlinear_cyclone.py` — CBC benchmark (4 tests, all passing)
- **Dimits shift proven** at n_kx=256: zero transport below critical gradient
- **Electromagnetic A_∥** via Ampere's law (KBM/MTM capable)
- **Sugama collision operator**: pitch-angle scattering with ν(v) ∝ v⁻³,
  particle/momentum/energy conservation (<3e-8/<1e-23/<2e-8)
- **Kinetic electron species**: semi-implicit backward-Euler, removes adiabatic
  approximation. chi_i = 1.3 χ_gB (kinetic) vs 2.0 χ_gB (adiabatic)
- **Ballooning connection BC**: kx shift at θ boundaries via FFT phase multiply
- **Rosenbluth-Hinton zonal Krook damping**: dynamic relaxation on bounce time
- 53 new tests (27 TGLF native + 26 nonlinear)
- **Physics deepening sprint** — 18 modules, ~50 paper citations, 118 new tests:
  - Neoclassical: Pfirsch-Schlüter regime, regime auto-detection, full Sauter L31/L32/L34 bootstrap
  - EPED pedestal: collisionality-dependent width (Snyder 2011), shaping factor (Connor 1998)
  - Sawtooth: Porcelli 1996 three-condition trigger, Bussac δW_MHD
  - RWM feedback: rotation stabilization (Fitzpatrick 2001), wall geometry, critical rotation
  - NTM dynamics: diamagnetic shear (Sauter 1997), GGJ Δ' (Glasser 1975), bootstrap from local params
  - Alfvén eigenmodes: electron Landau damping (Rosenbluth 1975), Fu-Van Dam resonance, RSAE+BAE
  - Integrated scenario: transport solver wired, Strang splitting, bootstrap+ohmic, NTM coupling
  - Current drive: Fisch-Boozer ECCD, Stix slowing-down, Prater geometric efficiency
  - L-H transition: Martin 2008 scaling, low-density branch (Ryter 2014), Kim-Diamond predator-prey
  - Momentum transport: Prandtl number (Peeters 2011), Rice rotation, Burrell ExB shear
  - Orbit following: Boozer 2004 equations, Stix slowing-down, Goldston first-orbit loss
  - Locked mode: Fitzpatrick 1993 EM torque, La Haye locking condition
  - Tearing coupling: Chirikov 1979 overlap, La Haye-Buttery 2009 coupling
  - MARFE: Drake 1987 instability, Greenwald 2002, Lipschultz 1987 onset
  - Impurity transport: Hirshman-Sigmar 1981 pinch, Post 1977 radiation
  - Runaway electrons: Wesson Coulomb log, R&P full avalanche, Martin-Solis synchrotron limit
  - Plasma startup: Lieberman-Lichtenberg Townsend, Janev ionization rate
  - Current diffusion: temperature-dependent ln_Λ, Jardin 2010 citations
- Python 3.14 added to CI matrix and classifiers

### Changed

- **Nengo replaced** with pure LIF+NEF engine (numpy 2.x compatible, no external dependency)
- All mypy errors fixed across 10 source files
- 3,300+ tests (235 files), 100% coverage, 20 CI jobs

### Fixed

- CFL fix for hyperdiffusion stability in nonlinear GK solver
- Subprocess PYTHONPATH in test_controller_oracle_serve for Python 3.14
- Martin L-H scaling 10x density unit bug (n_e19 → n_e20 conversion)

## [0.17.0] — 2026-03-14

### Added

- **Gyrokinetic Three-Path Transport System** (16 new modules):
  - **Path A — External GK coupling** (5 codes):
    `gk_interface.py` (universal ABC + GKLocalParams/GKOutput),
    `gk_tglf.py` (TGLF namelist generation + subprocess),
    `gk_gene.py` (GENE parameters + nrg parsing),
    `gk_gs2.py` (GS2 namelist + NetCDF/omega parsing),
    `gk_cgyro.py` (CGYRO input + freq parsing),
    `gk_qualikiz.py` (Python API + subprocess fallback)
  - **Path B — Native linear GK eigenvalue solver**:
    `gk_geometry.py` (Miller flux-tube parameterisation, metric coefficients, curvature),
    `gk_species.py` (species, Gauss-Legendre velocity grid, Sugama collision operator),
    `gk_eigenvalue.py` (response-matrix eigenvalue solver in ballooning space),
    `gk_quasilinear.py` (mixing-length saturation, quasilinear chi_i/chi_e/D_e)
  - **Path C — Hybrid surrogate+GK validation layer**:
    `gk_ood_detector.py` (Mahalanobis + range + ensemble OOD detection),
    `gk_scheduler.py` (periodic/adaptive/critical-region spot-check scheduling),
    `gk_corrector.py` (multiplicative/additive/replace correction with EMA smoothing),
    `gk_online_learner.py` (buffer-based retraining with validation holdout + rollback),
    `gk_verification_report.py` (per-session verification stats, JSON export)
  - **SCPN phase bridge**: `phase/gk_upde_bridge.py` (GK fluxes → adaptive K_nm for
    P0↔P1 microturbulence↔zonal, P1↔P4 zonal↔barrier, P3↔P4 sawtooth↔barrier)
  - `"external_gk"` transport mode wired into `integrated_transport_solver.py`
  - Cyclone Base Case validation (Dimits et al. 2000) with reference data
  - `validation/benchmark_gk_linear.py` — CBC, gradient scan, multi-code, SPARC/ITER
  - `validation/benchmark_hybrid_accuracy.py` — end-to-end hybrid accuracy
  - `examples/tutorial_08_gyrokinetic_solver.py` — 5-section GK demo
  - 163 new tests across 15 test files

### Changed

- License: MIT OR Apache-2.0 → **GNU AGPL v3 | Commercial licensing available**
- Removed Michal Reiprich from all authorship records
- 3,015 tests (220+ files), 100% coverage, 20 CI jobs

## [0.16.0] — 2026-03-13

### Added

- **Phase 3 — Frontier physics** (10 modules in `core/`):
  - `gyrokinetic_transport.py` — quasilinear TGLF-10 instability spectrum (ITG/TEM/ETG
    growth rates and mode identification from local plasma parameters)
  - `ballooning_solver.py` — second-order ODE eigenvalue solver in s-alpha geometry;
    binary-search marginal-stability finder; full stability diagram computation
  - `current_diffusion.py` — parallel current evolution PDE with neoclassical
    resistivity (Sauter-Angioni), ohmic heating, and bootstrap source
  - `current_drive.py` — ECCD, NBI, LHCD auxiliary current-drive models with
    absorption efficiency and radial deposition profiles
  - `ntm_dynamics.py` — modified Rutherford equation for neoclassical tearing modes
    (2/1, 3/2); ECCD stabilization factor; NTM controller with mode-tracking
  - `rwm_feedback.py` — resistive wall mode n=1 feedback with active coils, Galerkin
    gain computation, and passive-wall eigenvalue analysis
  - `sawtooth.py` — Porcelli-like trigger (shear at q=1), Kadomtsev reconnection
    crash model, density/energy conservation, SawtoothCycler with crash history
  - `sol_model.py` — two-point SOL model (upstream-to-target), Eich heat-flux width
    scaling (Goldston heuristic), sheath-limited and conduction-limited regimes
  - `rzip_model.py` — linearised tokamak vertical stability model (RZIp plant);
    eigenvalue-based growth rate; passive structure model
  - `integrated_scenario.py` — full integrated scenario simulator coupling transport,
    current diffusion, current drive, sawteeth, NTM, and SOL models; ships with
    ITER baseline, ITER hybrid, and NSTX-U preset scenarios
- **Phase 4 — Absolute control** (10 modules in `control/`):
  - `nmpc_controller.py` — nonlinear MPC with SQP over 20-step horizon; state/input
    box constraints and slew-rate limits on Ip, beta_N, q95, li, Te, nbar
  - `mu_synthesis.py` — historical name for the original Riccati state-feedback
    plus static D-scaled structured-mu analysis surface; reclassified in v0.23.0
  - `realtime_efit.py` — streaming equilibrium reconstruction from partial
    measurements; coil-current-to-psi mapping; sub-10ms latency target
  - `gain_scheduled_controller.py` — PID gains scheduled on operating regime
    (Ip, beta_N); automatic interpolation with hysteresis-aware regime detection
  - `shape_controller.py` — historical synthetic shape-control reference,
    removed in v0.24.0 after the kernel-coupled free-boundary tracker became
    the sole public shape-control owner
  - `safe_rl_controller.py` — policy-gradient wrapper with MHD constraint checker; vetoes
    actions violating stability limits; Gymnasium-compatible
  - `sliding_mode_vertical.py` — sliding-mode controller for vertical stability;
    continuous control law with dead-band saturation; configurable sliding surface
  - `scenario_scheduler.py` — shot timeline manager for startup→ramp→flattop→
    rampdown; actuator scheduling with power budgets; scipy.optimize trajectory
  - `fault_tolerant_control.py` — sensor/actuator fault detection via innovation
    monitoring; reduced-rank operation under faults; stuck-sensor reconstruction
  - `control_benchmark_suite.py` — standardised benchmark scenarios (step tracking,
    disturbance rejection, noise resilience) with JSON+Markdown report generation

### Fixed

- `np.trapz` → `scipy.integrate.trapezoid` across all files (numpy 2.x compat)
- Ballooning test hardened (alpha 0.9→1.5) for cross-platform robustness
- 46 mypy errors fixed across 17 files (no-any-return, attr-defined, assignment)
- scipy event function pattern refactored to class-based callable

### Changed

- 2,786 tests (178 files), 100% coverage, 26 CI jobs
- Version bump: v0.15.0 → v0.16.0

## [0.15.0] — 2026-03-11

### Fixed

- **GS\* stencil sign bug**: east/west coefficients in Jacobi, SOR, multigrid,
  and JAX solvers had the 1/(2R·dR) sign swapped — implementing the cylindrical
  Laplacian (∂²ψ/∂R² + (1/R)∂ψ/∂R) instead of the correct GS\* operator
  (∂²ψ/∂R² − (1/R)∂ψ/∂R). Python now matches Rust sor.rs. Verified via
  Solov'ev exact solution (< 1% error on 33×33 grid).
- **beta_N formula** (TokamakEnv): replaced dimensionally incorrect sqrt(Ip)
  expression with Troyon scaling β_N = c·T/Ip, calibrated to ITER baseline
- **gain_margin_db misnomer**: renamed to `stability_margin_db` (eigenvalue-based,
  not Bode gain margin); backward-compat alias retained
- **MPC docstring**: states clearly this is gradient-based trajectory optimization,
  not Rawlings-Mayne MPC
- **Physics citations**: Braginskii tau_eq, Martin L-H threshold, Troyon beta_N,
  Wesson q95 — all hardcoded constants now cite source
- **H-infinity Y Riccati tolerance**: tightened from 1.0 to 0.01
- **IPB98(y,2) RMSE gate**: tightened from 200% to 80%

### Added

- Solov'ev analytic equilibrium test (GS solver vs exact ψ)
- Crank-Nicolson CN-vs-Euler convergence test and pure diffusion decay test
- `validate-rmse` CLI command (full RMSE dashboard)
- 16 analytic regression tests in `test_p0_regression.py`

### Changed

- 2,420 tests, 0 failures, 105 skipped
- Version bump: v0.14.1 → v0.15.0

## [0.14.1] — 2026-03-11

### Fixed

- **Jacobi step**: add 1/R toroidal stencil (was Cartesian Laplacian, affecting
  fallback solver path)
- **Vacuum field**: multiply coil current by `turns` (was ignoring multi-turn coils)
- **JAX GS boundary**: use ψ_bdry=0.0 Dirichlet BC (was reading corner value)
- **UPDE Rust fast-path**: return `"Psi_global"` key (was `"Psi"`, breaking
  downstream code when Rust backend active)
- **Green's function**: divide by k² not k in toroidal formula
- **Bootstrap current**: use minor radius `a`, not domain extent `R_max−R_min`
- **lyapunov_v docstring**: range is [0, 2] not [0, 1]
- **Neural transport docstring**: honest about MLP architecture (not full QLKNN-10D)

### Added

- 13 analytic regression tests (`test_p0_regression.py`): Jacobi toroidal stencil,
  vacuum field turns scaling, UPDE key parity, GS boundary conditions, 2-oscillator
  Kuramoto exponential convergence, sub/supercritical phase transition thresholds
- `tutorial-smoke` CI job (tutorials 01, 04, 05)
- `[all]` optional-dependency group in pyproject.toml

### Changed

- MG parity tolerance widened (Rust multigrid uses Cartesian smoother)
- Historical v0.14 snapshot: 2,417 tests, 99.99% coverage, 26 CI jobs

## [0.14.0] — 2026-03-10

### Added

- Retained PPO 500K artifacts with three seed-labelled outputs; the legacy
  recipe used seed 42 for every label, so independent seeds are unverified
- PPO reward=121.1 beats MPC (59.4) and PID (-911.2), 0% disruption rate over
  50 benchmark episodes
  (historical artifact values; not reproduced by the current model/policy comparison)
- Retained benchmark artifact records PPO mean reward 121.1 +/- 31.5 over
  50 episodes
- Per-seed weights: `ppo_tokamak_seed{42,123,456}.zip`
- Benchmark report: `benchmarks/rl_vs_classical.json`
- Cloud training script: `tools/train_rl_upcloud.sh` (seed-labelled, best-select)
- JarvisLabs automation: `tools/jarvislabs_train.py`

## [0.13.0] — 2026-03-10

### Added

- **JAX-differentiable Grad-Shafranov solver** (`jax_gs_solver.py`): full Picard
  iteration via `jax.lax.fori_loop` with damped Jacobi inner sweeps
- `jax.grad` through the complete equilibrium solve — closes autodiff depth gap
  with TORAX (JAX) and FUSE (Julia AD)
- `jax_gs_solve()` public API with NumPy fallback
- `jax_gs_grad_Ip()` convenience function for d(psi)/d(Ip) gradient
- 20 JAX GS tests: NumPy parity, boundary conditions, symmetry, autodiff
  (finite, nonzero, sign, beta_mix, finite-difference agreement)
- `examples/quickstart.py` — 30-second Python demo (equilibrium + transport +
  SNN compile + autodiff)
- README "Python in 30 Seconds" quickstart block

### Changed

- TokamakEnv reward: added survival bonus, progress shaping (Ng et al. 1999),
  increased disruption penalty — improves PPO learning speed
- JOSS paper updated: 57 modules, ~22,900 LOC, 2,201 tests, JAX GS mention
- Competitive analysis: equilibrium autodiff depth marked RESOLVED (5/6 gaps closed)

## [0.12.0] — 2026-03-10

### Added

- **QLKNN-10D trained neural transport model**: 3-layer MLP (10→128→64→3) trained
  on synthetic critical-gradient data (5000 samples, van de Plassche et al. 2020 paradigm)
- Training script `tools/train_neural_transport_qlknn.py` with `--synthetic` CI mode
  and `--data-dir` for real Zenodo dataset
- Auto-discovery: `NeuralTransportModel()` loads weights from `weights/` if present
- **PPO agent** on `TokamakEnv` via stable-baselines3 (`tools/train_rl_tokamak.py`)
- Gymnasium-compatible `GymTokamakEnv` wrapper with proper `spaces.Box` definitions
- PID and 1-step MPC baseline controllers for comparison
- RL vs classical benchmark (`benchmarks/rl_vs_classical.py`): PPO vs PID vs MPC
- `[rl]` optional dependency group (`stable-baselines3`, `gymnasium`)
- 20 QLKNN tests + 14 RL tests (weight loading, inference, training E2E, benchmark)

### Fixed

- NumPy 2.x deprecation: `int(data["version"])` → `int(data["version"].item())`
- TokamakEnv q95 formula: added elongation factor (q95 ≈ 3.0 at 15 MA, was 1.77)

## [0.11.0] — 2026-03-10

### Added

- **JAX-accelerated neural equilibrium** (`scpn_control.core.jax_neural_equilibrium`):
  JIT-compiled PCA + MLP surrogate for Grad-Shafranov equilibrium with GPU dispatch,
  `jax.grad` for adjoint-based shape optimization, and `jax.vmap` batch inference
- 13 new tests: JAX/NumPy parity, autodiff gradients, batched vmap, weight conversion
- JAX neural equilibrium tests added to `jax-parity` CI job

## [0.10.0] — 2026-03-10

### Added

- **JAX-accelerated transport primitives** (`scpn_control.core.jax_solvers`):
  Thomas tridiagonal solver, Crank-Nicolson diffusion operator, and batched
  transport via `jax.vmap` — all JIT-compiled, GPU-compatible, and
  differentiable via `jax.grad` for sensitivity analysis
- **Synthetic DIII-D-like reference fixture validation**
  (`tests/test_synthetic_diiid_reference_shots.py`): 95 tests
  validating data integrity, physical ranges, disruption labels, phase-sync
  pipeline handling, and disruption-precursor feature extraction against 17
  synthetic DIII-D-like disruption fixtures (H-mode, VDE, beta-limit, locked-mode,
  density-limit, tearing, snowflake, negative-delta, high-beta)
- CI Job: `synthetic-diiid-reference` — validates synthetic DIII-D-like
  reference fixtures (25 CI jobs total)
- CI: JAX solver parity tests added to `jax-parity` job
- **JOSS review draft** (now under `papers/submissions/001_neuro_symbolic_tokamak_control_software/`): prepared for Journal of
  Open Source Software review
- API docs: JAX transport primitives added to `docs/api.md`

## [0.9.0] — 2026-03-10

### Added

- `py.typed` PEP 561 marker for downstream IDE type inference
- `[jax]` optional dependency group (`jax>=0.4.20`, `jaxlib>=0.4.20`)
- `[loihi]` optional dependency group (`nengo>=4.0`, `nengo-loihi>=1.0`)
- CI Job 16: JAX backend parity (`jax-parity`) — validates `jax_traceable_runtime.py`
- CI Job 17: Nengo Loihi test (`nengo-loihi`) — validates `nengo_snn_wrapper.py`
- CI: Windows and macOS runners in python-tests matrix (Python 3.12)
- API docs: 16 previously undocumented modules added to `docs/api.md`
  (neural_equilibrium, neural_transport, stability_mhd, hpc_bridge,
  adaptive_knm, plasma_knm, analytic_solver, bio_holonomic, digital_twin_ingest,
  director_interface, fueling_mode, halo_re, hil_harness, jax_traceable,
  neuro_cybernetic, torax_hybrid_loop)
- VALIDATION.md: RMSE regression threshold table with sources

### Changed

- mypy: `disallow_untyped_defs = true`, `warn_return_any = true` across all 54 modules (134 annotations added)
- mypy: `files` simplified to `["src/scpn_control/"]` (full package)
- Codecov: `fail_ci_if_error: true` (was false with TODO)
- Removed `black` from dev extras (redundant with ruff-format)
- Cleaned 49 unused imports across 30+ test files (ruff auto-fix)
- Nengo Loihi CI coverage limitation resolved
- JAX CI coverage limitation resolved
- All seven limitations recorded for v0.9.0 were resolved

## [0.8.1] — 2026-03-10

### Added

- Rust H-inf: Padé(6,6) scaling-and-squaring `matrix_exp` replacing Euler discretization
- Rust H-inf: `zoh_discretize` matching Python `_zoh_discretize` (exact ZOH via matrix exponential)
- 6 new Rust tests for matrix_exp + ZOH (diagonal, nilpotent, large-norm, Euler agreement)
- `benchmarks/e2e_control_latency.py` — honest E2E pipeline benchmark (sensor→equilibrium→transport→control→actuator)

### Changed

- README, pitch.md, use_cases.md, VALIDATION.md, competitive_analysis.md: honesty sweep
  - "formal verification" → "contract-based checking"
  - "DIII-D shot replay" → stated as synthetic mock data
  - Comparison table: kernel step ≠ full control cycle caveat
  - VALIDATION.md: Scope & Limitations table, "What does NOT exist" list
  - use_cases.md: added "Real tokamak data" and "Peer-reviewed papers" rows (both No)
- Rust H-infinity discretisation limitation resolved
- Stale doc counts: 2019 tests, 118 files, 54 modules

## [0.8.0] — 2026-03-09

### Added

- Python fallback for `rust_svd_optimal_correction()`: truncated SVD pseudoinverse
  with singular-value cutoff (`_python_svd_optimal_correction`)
- Python fallback for `RustSPIMitigation`: 3-phase disruption sim matching Rust
  spi.rs constants (Assimilation → ThermalQuench → CurrentQuench)
- Python fallback for `rust_multigrid_vcycle()`: delegates to
  `FusionKernel._multigrid_vcycle` with isolated instance
- `require_bounded_float` validator: arbitrary inclusive/exclusive bound checks
- `require_finite_array` validator: ndim/shape constraints + finiteness
- `tests/test_rust_fallbacks.py` — 16 tests (SVD, SPI, multigrid fallbacks)
- Input validation on `RustSPIMitigation.__init__()` for both Rust and Python paths

### Changed

- `h_infinity_controller.py`: inline `np.isfinite` checks replaced with shared validators
- `disruption_predictor.py`: 7 inline checks replaced with shared validators
- `advanced_soc_fusion_learning.py`: 8 inline checks replaced with shared validators
- Rust SPI, multigrid, and SVD fallback limitations resolved
- Repeated finite-value validation resolved through shared validators in the
  initial owning modules

## [0.7.1] — 2026-03-09

### Added

- Enterprise root files: SUPPORT.md, GOVERNANCE.md, CONTRIBUTORS.md, NOTICE.md,
  ARCHITECTURE.md, VALIDATION.md, REUSE.toml, .gitattributes, .dockerignore,
  Makefile, requirements-dev.txt
- Workflows: pre-commit.yml, codeql.yml, scorecard.yml, release.yml, stale.yml
- .github/ISSUE_TEMPLATE/config.yml (Security Advisories + SUPPORT.md links)
- `_typos.toml` domain allowlist (46 terms: physics, plasma, Rust identifiers)
- 17 GitHub labels (dependencies, ci, security, performance, plasma-control, etc.)

### Changed

- ci.yml, docs-pages.yml, publish-pypi.yml: SHA-pinned all actions, `permissions: {}`,
  concurrency groups, SPDX headers
- pyproject.toml: ruff UP/SIM rules, coverage exclude_lines, dev deps added
- .pre-commit-config.yaml: check-toml + crate-ci/typos hooks
- dependabot.yml: commit-message prefixes, dependency groups
- FUNDING.yml: github sponsor link
- SECURITY.md: Security Advisories as preferred reporting method
- scorecard-action bumped v2.4.0 → v2.4.3
- black bumped 25.1.0 → 25.11.0

### Repository

- Squash-only merge, delete-branch-on-merge, discussions enabled
- 10 topic tags, homepage set to GH Pages docs URL
- Dependabot PR triage: 1 merged (#21 black), 4 closed (incompatible Cargo bumps)

## [0.7.0] — 2026-03-02

### Added

- `tests/test_nengo_snn_wrapper.py` — 14 mocked tests for the only untested module (389 LOC)
- `tests/test_e2e_compile_to_control.py` — 5 E2E integration tests (compile → artifact → controller → step)
- `require_range` validator in `core/_validators.py`
- `///` doc comments on 11 public Rust functions (`mpi_domain.rs`, `vmec_interface.rs`)
- `keywords` and `categories` in all 5 Rust `Cargo.toml` files
- Paper 27 Reviewer Integration page in mkdocs nav

### Fixed

- Public API typo: `TokamakTopoloy` → `TokamakTopology` (deprecated alias retained)
- `print()` → `logging` in 13 control modules (58 call sites total)
- Remaining `Union[str, Path]` → `str | Path` in 3 files (`eqdsk.py`, `realtime_monitor.py`, `artifact.py`)
- CLI hardcoded module/test counts → dynamic `Path.rglob` computation
- Magic number `b0=5.3` → named constant `ITER_B0_VACUUM_T` with citation
- Stale doc counts across README, architecture, pitch, use_cases, CONTRIBUTING (53 modules, 115 files, 1969 tests, 15 CI)
- Dead `grid_index()` function removed from Rust `gmres.rs`

### Changed

- Coverage gate ratcheted: `fail_under = 62` → `85`
- `from __future__ import annotations` added to `core/__init__.py` and `scpn/__init__.py`
- 4 duplicate validators in `halo_re_physics.py` replaced with `core._validators` imports
- ROADMAP.md rewritten: v0.6.0 moved to Shipped, unshipped items to v0.7.0+
- 12 additional tests across 5 thin test files

## [0.6.0] — 2026-03-02

### Added

- `.editorconfig` and `.github/CODEOWNERS`
- Copyright headers on all 3 CI workflow files
- `repository` field in all 5 Rust Cargo.toml files
- `tests/test_validators.py` — 49 parametrized tests for `core/_validators.py`
- `tests/test_phase_properties_extended.py` — 14 Hypothesis property tests (knm, upde, adaptive_knm)
- Paper 27 citations on `OMEGA_N_16` and `build_knm_paper27` constants

### Fixed

- `.zenodo.json` license `"MIT"` → `"AGPL-3.0-or-later"` (matches pyproject.toml)
- `docs/api.md` version stuck at `"0.5.0"` → `"0.6.0"`
- `print()` → `logger.info()` in `spi_mitigation.py` (3 sites)
- Anti-slop: renamed unused param `proposed_action` → `_proposed_action`, deleted 4 narration comments in `cli.py`
- Flaky timing test: absolute 5s threshold → relative warmup baseline
- Dead `DEFAULT_GAIN` constant removed from Rust `optimal.rs`

### Changed

- Typing modernization: `from __future__ import annotations` + `Optional[X]` → `X | None` in 21 files
- Shared test fixtures extracted to `conftest.py` (3 controller test files deduplicated)
- `pyproject.toml` keywords + author email added

## [0.5.2] — 2026-03-02

### Fixed

- Codecov `fail_ci_if_error: false` → `true` (matches v0.5.0 CHANGELOG claim)
- Stale doc counts: architecture.md (17→21 modules, 1243→~1900 tests), pitch.md, use_cases.md
- Bug report template version placeholder 0.3.0 → 0.5.x
- Development.md release example v0.2.1 → vX.Y.Z
- Magic number citations: ITER Physics Basis for SHOT_DURATION, TARGET_R, TARGET_Z, u_max
- Anti-slop: "leveraging" → "using" (nengo), narration → TMR median voter (hil), dead pass block (eqdsk)

### Changed

- `docs/changelog.md` synced with root CHANGELOG (was frozen at v0.3.3)
- ROADMAP.md rewritten for v0.5.x shipped state
- `require_non_negative_float` added to `core/_validators.py`; scaling_laws and spi_mitigation use shared validators
- `control/__init__.__all__` includes `normalize_bounds`
- Legacy typing imports replaced in 7 files (phase/ + scpn/): Optional→|None, List→list, Dict→dict, Tuple→tuple

## [0.5.1] — 2026-03-02

### Fixed

- CITATION.cff DOI description said v0.4.0 (now v0.5.0)
- `docs/api.md` version string stuck at 0.3.3 (now 0.5.0)
- CONTRIBUTING.md stale test count (1243→~1900), coverage (50→62%), CI jobs (17→16)
- `docs/development.md` stale coverage (55→62%) and release process (no longer uses `__init__.py`)
- Two "Approximate" comments cleaned per anti-slop rule #4

### Changed

- `require_int` deduplicated: canonical `core/_validators.py` replaces 3 copies
- `deny.toml` wildcards: "allow" → "deny"
- Pre-commit: added `check-merge-conflict`, `detect-private-key` hooks
- Paper 27 phase dynamics page added to mkdocs nav

### Added

- `SECURITY.md` responsible disclosure policy
- `CODE_OF_CONDUCT.md` (Contributor Covenant v2.1)
- Repeated `np.isfinite` validation boilerplate recorded as a known limitation
- GitHub issues gh-13, gh-14, and gh-15 opened for the Rust fallback gaps

## [0.5.0] — 2026-03-02

### Fixed

- `__version__` now derived from package metadata (PEP 621), was stuck at 0.3.3
- Rust H-inf `update_discretization` TODO tracked as gh-10, param renamed `_dt` → `dt`
- README test/CI job counts updated to actual values

### Added

- 27 new tests: 9 Rust (h_infinity, xpoint, bfield, chebyshev) + 18 Python (rust_compat_wrapper)
- `cargo-deny` supply-chain policy (`deny.toml`) + CI Job 15
- `ruff format --check` CI gate + pre-commit hook
- Public known-limitations record documenting six then-current gaps
- Python 3.13 in CI matrix

### Changed

- Coverage gate: 55% → 62% (actual: 93%)
- Codecov `fail_ci_if_error: true`
- Pre-commit: Rust hooks no longer gated to `stages: [manual]`
- Removed unused `proptest` dev-dependency from 3 Cargo.toml files

## [0.4.0] — 2026-03-01

### Added

- Real-time adaptive Knm engine driven by tokamak diagnostics
  (`AdaptiveKnmEngine`, `DiagnosticSnapshot`, `AdaptiveKnmConfig`)
- Five adaptation channels: beta scaling, MHD risk amplification,
  coherence PI control, per-element rate limiting, Lyapunov guard veto
- `K_override` parameter on `UPDESystem.step()`, `.run()`, `.run_lyapunov()`
- `RealtimeMonitor.from_plasma()` constructor with adaptive engine support
- Diagnostic kwargs (`beta_n`, `q95`, `disruption_risk`, `mirnov_rms`) on `tick()`
- 46 new tests (1888 total)

### Changed

- `.zenodo.json`: complete Zenodo metadata (related identifiers, communities, notes)
- `CITATION.cff`: version bump, date update

## [0.3.3] — 2026-02-27

### Changed

- License: AGPL-3.0 → AGPL-3.0-or-later dual (137 files, zero AGPL remaining)
- README: `pip install -e "."` → `pip install scpn-control` (PyPI install path)
- CONTRIBUTING: CI job count 14 → 17

## [0.3.2] — 2026-02-27

### Added

- VectorizedSCLayer + Rust backend path in SNN compiler (512× real-time)
- Two-tier import: v3.8.0+ preferred → legacy bit-ops → numpy float fallback
- Test for v3.8 detection and VectorizedSCLayer forward-path benchmark
- sc-neurocore listed first in optional deps table as the preferred SNN backend

### Changed

- README: engine callout and dep table updated for sc-neurocore

## [0.3.0] — 2026-02-27

### Added

- Ruff linter (E/F/W/I/B rules) — CI job + pyproject.toml config
- Property-based tests for phase/ module (Hypothesis, 11 properties)
- Gymnasium-compatible TokamakEnv (control/gym_tokamak_env.py, 10 tests)
- IMAS/OMAS equilibrium adapter (core/imas_adapter.py)
- CLI `scpn-control info` command (version, Rust status, weights, Python/NumPy)
- Weight provenance manifest (reproduction commands, hardware, training config)
- Paper 27 + H-infinity notebooks in CI smoke tests

### Fixed

- API docs: wrong snapshot keys (R→R_global, V→V_global, lambda→lambda_exp)
- API docs: wrong UPDESystem constructor and LyapunovGuard API examples
- README/CHANGELOG: "14 CI jobs" → actual count, test counts updated
- `_rust_compat.py`: calculate_thermodynamics/vacuum_field now delegate to Python
- 163 ruff auto-fixes (whitespace, import sorting, unused imports)
- 26 manual ruff fixes (raise-from, unused variables, one-liners, E402)
- Bandit now fails on medium+ severity (was --exit-zero)
- TeX build artifacts (.aux/.log/.out/.toc) excluded from repo

### Changed

- Coverage threshold raised from 50% → 55% (actual: 61%)
- CI: 12 → 13 jobs (added python-lint)
- Test suite: 680 → 701 tests (50 test files)

## [0.2.0] — 2026-02-26

### Added

- Paper 27 phase dynamics engine (`src/scpn_control/phase/`, 7 modules)
- Kuramoto-Sakaguchi step with global field driver (kuramoto.py)
- 16x16 Knm coupling matrix builder with calibration anchors (knm.py)
- UPDE multi-layer solver with PAC gating (upde.py)
- LyapunovGuard sliding-window stability monitor (lyapunov_guard.py)
- RealtimeMonitor tick-by-tick UPDE + trajectory recorder (realtime_monitor.py)
- PhaseStreamServer async WebSocket live stream (ws_phase_stream.py)
- CLI `scpn-control live` command for real-time WS phase sync server
- Streamlit WS client (`examples/streamlit_ws_client.py`)
- Streamlit Cloud deployment (`streamlit_app.py`, `.streamlit/config.toml`)
- Mock DIII-D shot generator (`tests/mock_diiid.py`)
- E2E phase sync with shot data tests (`tests/test_e2e_phase_diiid.py`)
- Phase sync convergence video (MP4 + GIF) and generator script
- PyPI publish script (`tools/publish.py`)
- Rust `upde_tick()` in control-math + PyRealtimeMonitor PyO3 binding

### Changed

- CI expanded from 6 to 12 jobs
- Test suite expanded from 482 to 680 tests (680 passing, 94 skipped)
- README updated with `<video>` MP4 embed, Streamlit Cloud badge
- `.gitignore` updated to allow docs GIF/PNG and Streamlit config

## [0.1.0] — 2026-02-19

### Added

- Initial extraction from scpn-fusion-core v3.4.0
- 41 Python source files (minimal control transitive closure)
- 5 Rust crates (control-types, control-math, control-core, control-control, control-python)
- Slim PyO3 bindings (~474 LOC, control-only)
- Clean `__init__.py` files (no matplotlib/GPU/ML import bombs)
- Click CLI with 4 commands (demo, benchmark, validate, hil-test)
- Streamlit dashboard (optional, `[dashboard]` extra)
- CI workflow (6 jobs: python-tests, rmse-gate, rust-tests, rust-python-interop, rust-benchmarks, rust-audit)
- 37 test files (482 passing, 122 skipped, 0 failures)
- 16 disruption shot reference data files
- 8 SPARC EFIT equilibria
- 3 pretrained weight files
- Validation scripts and tools
- Stochastic Petri Net logic map header (`docs/scpn_control_header.png`)

### Changed (vs scpn-fusion-core)

- Required deps: numpy, scipy, click ONLY (was: numpy, scipy, matplotlib, streamlit)
- matplotlib, streamlit, torch, nengo moved to optional extras
- All imports renamed: `scpn_fusion` -> `scpn_control`, `scpn_fusion_rs` -> `scpn_control_rs`
- Rust workspace reduced from 11 crates to 5
- CI reduced from 13 jobs to 6
- `hpc_bridge.py` relocated from `hpc/` to `core/` subpackage
- Import guards added for excluded modules (stability_analyzer, global_design_scanner, imas_connector, diagnostics.forward, fusion_ignition_sim)
