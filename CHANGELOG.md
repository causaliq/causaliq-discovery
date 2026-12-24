# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial project structure and scaffolding with environment setup, dummy CLI,
  pytest testing and CI testing on github.
- **Parallel-safe data reuse** - `data_cache.load_cached_data` gives each
  workflow job its own working copy of the cached dataset, so matrix jobs
  running in parallel no longer disturb one another's sampling while the
  input file is still read once per run at the maximum matrix sample size.
  Requires a `causaliq-data` with `NumPy.copy_working_state()`

### Changed
- **Version 2 metadata** - directory `_meta.json` files now use the shared
  schema version 2 envelope (`provenance`, `parameters`, `result`, `history`)
  and no longer contain an `objects` map; object files identify their type.
  Requires `causaliq-core>=0.8.0.dev8` and
  `causaliq-workflow>=0.6.0.dev9`.
- **Standardised metadata fields** - `_meta.json` no longer records a
  top-level `created_at`; the metadata block `inputs` is now `parameters`,
  and provenance uses `started` and `elapsed` instead of `started_at`,
  `finished_at` and `duration_seconds`.
- **`learn_graph` metadata** - `learn_graph` now returns the explicit
  `parameters`/`result` action metadata mapping.  `parameters` lists every
  supported action parameter with implied defaults made explicit and
  `null` where a parameter has no value; `result` holds only outcomes.
  `randomise`, `seed` and `reference` moved to `parameters`, and
  `algorithm_seconds` was renamed `elapsed_algorithm`.
- Python 3.14 is now supported and tested in CI, and the default development
  interpreter is Python 3.12.

### Deprecated
- Nothing yet

### Removed
- **`learn_graph` metadata fields** - `num_runs`, `elapsed_seconds`,
  `output_total_seconds`, `algorithm_total_seconds`, `num_nodes`,
  `num_edges` and `output_seconds` are no longer recorded.  Use the
  learnt graph, provenance `elapsed` and `result.elapsed_algorithm`
  instead.
- Python 3.9 support: `requires-python` is now `>=3.10`, and the development
  environments, CI matrix and generated scripts cover Python 3.10 to 3.14.

### Fixed

- **Categorical input with integer columns** - CSV files containing
  integer-valued categorical columns alongside string columns (such as the
  `water` network states `3`-`6`) are now treated as categorical rather than
  rejected with "Integer columns are not supported".  Pure-integer columns
  remain unsupported and still raise that error.
- **Parallel data cache loading** - `data_cache.load_cached_data` now
  serialises cache fills so concurrent matrix jobs do not read the same
  dataset twice, and it only reloads partial caches when a larger or
  whole-file read is required.
- **bnlearn state ordering** - discrete columns are now written as raw
  integer codes and decoded to R factors in R from their category labels.
  R's own locale collation determines the factor level order, matching legacy
  `read.csv(colClasses = "factor")` ordering (including labels such as `x_175`
  where Python and R sorting differ).  Score-specific arguments unused by the
  selected score (such as `iss` for BIC) are no longer passed to R.
- **Memory admission for bnlearn jobs** - each bnlearn `learn_graph` call now
  reserves an estimated memory budget (based on sample rows and columns, with
  a safety factor covering R factor storage and bnlearn caches) before data
  preparation and the R subprocess start.  Concurrent workflow jobs run while
  their combined estimates fit the budget; larger jobs are queued, and a job
  larger than the whole budget runs alone.  Small jobs may backfill remaining
  budget when a larger queued job is blocked, avoiding head-of-line delays.
  The budget is half of total physical memory.  Requires `psutil`.
- **Documentation build** - the `docs` extra pins `mkdocstrings==1.0.8` and
  `mkdocstrings-python==2.0.11` for Python 3.11 and later. `mkdocstrings`
  0.30.1 failed to render any page because `pymdown-extensions`, which
  `mkdocs-material` pulls in, now requires the Markdown instance in the
  highlighter.
- **bnlearn variant runtime** - the sample is now handed to R as a temporary
  CSV datafile instead of generated R source literals. Literal serialisation
  made the R parser build one vector per value, so runtime grew faster than
  the sample size: an 8-variable discrete sample took 0.04 s to load at 1,000
  rows but 54 s at 100,000 rows, and over an hour at 1,000,000 rows. The
  same sample now loads in 0.2 s and 1.3 s respectively, and learnt graphs
  are unchanged. Requires `causaliq-core>=0.8.0.dev13`.
- **`learn_graph` output parameter** - the effective `output` value is now
  echoed into the `parameters` block when the workflow executor supplies the
  destination through an open cache rather than the action inputs.
- **`learn_graph` graph type** - `result.graph_type` is only recorded when a
  graph was produced; failed runs omit it.
- **Analysis dependency** - require `causaliq-analysis>=0.5.0.dev1`,
  which uses `ActionPattern.AGGREGATE`; 0.4.0 declares the removed
  `ActionPattern.UPDATE` and fails to import with `causaliq-core>=0.8.0.dev7`.

### Security
- Nothing yet


## [0.1.0 Release Name] - 2025-12-21

### Added
- **First new feature**: Sentence describing feature
- etc.


### Changed
- **First changed feature**: sentence describing change to feature
- etc.

### Fixed
- sentence describing first fix
