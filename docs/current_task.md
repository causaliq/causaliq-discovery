# Investigate native R crashes in the bnlearn workflow

## Background

The variable-ordering replication is now complete: all 1287 graphs present in
`legacy.db` match, with zero failures and zero SHD discrepancies; the 201
`input_error` cells are expected because those combinations are absent from
`legacy.db`.  The validation results and the factor-ordering fix are recorded
in `causaliq-research/papers/variable-ordering/workflows/workflow_analysis.md`.

During the Dec 2026 replication runs, however, the machine suffered native
R crashes.  On Dec 23 these included:

- `pathfinder / HC_OPT / 4M`
- `sachs / HC_BAD / 5M`
- `child / HC_BAD / 5M`
- `diarrhoea / HC_BAD / 10M`

Windows Application Error events matched the completion times of those runs:
`Rscript.exe` raised access violations (`0xc0000005`) in `R.dll` and
`bnlearn.dll`.  The failure entries in the workflow cache contained a blank
`RRuntimeError` message because the R process died before printing an error.
Windows Error Reporting also logged BlueScreen bugchecks with codes `0xBE`
(attempted write to read-only memory) and `0x1A` (memory management).

Subsequent reruns did not reproduce the crashes: previously crashing cells
eventually reran successfully, including all cells in the final sequential
queue, with no new `Rscript` Application Error events.  R is 4.5.1 and
bnlearn is 5.0.2 on Windows; R 4.1.2 is also installed but cannot load
bnlearn 5.0.2 (which requires R >= 4.4).  R 4.6.2 is available on CRAN.  No
Rtools, conda or WSL installation is currently present.

Important user observation: the legacy code used to be run as parallel
processes at 80-90% CPU load without crashes, although it required manual
intervention to start and monitor processes.

## Key differences between legacy and current implementations

| Area | Legacy (`c:/dev/causaliq/discovery`) | Current CausalIQ |
|---|---|---|
| R entry point | `Rscript call\R\main.R <id>` (script file, no `--vanilla`) | `Rscript --vanilla -` (script piped via stdin) |
| Process launch | `Popen(..., shell=True)`, JSON args/results, no timeout | `subprocess.run(..., capture_output=True)`, direct argv, workflow timeout |
| Data passed to R | Original labels in CSV; R `read.csv(colClasses="factor", na.strings='*')` | Integer codes in CSV; R decodes factors from embedded labels using R locale sorting |
| bnlearn call | `hc(..., debug=TRUE)`, `options(warn=-1)`, `detach("package:stats", unload=TRUE)` before `library(bnlearn)` | `debug=FALSE` unless tracing; no `detach`; no warning suppression |
| Parallelism | Manually started separate processes | Workflow matrix with `--threads`, shared Python cache, per-process memory admission |

Relevant current files:

- `causaliq-core/src/causaliq_core/r/session.py` (`run_r_script`)
- `causaliq-discovery/src/causaliq_discovery/algorithms/bnlearn.py`
- `causaliq-discovery/src/causaliq_discovery/resources.py`
- legacy: `c:/dev/causaliq/discovery/call/r.py`,
  `call/bnlearn.py`, `call/R/main.R`, `call/R/bnlearn.R`

## Objective

Establish the cause of the native R crashes, or establish a well-evidenced
boundary for what can be ruled out, and put in place a tested mitigation,
diagnostic capture and documented supported environment.

## Out of scope and constraints

- Do not alter the completed variable-ordering results or legacy comparison.
- Use temporary scripts, temp libraries and throwaway workflow caches for
  experiments unless a deliberate cache rerun is required.
- Follow the Two Hats rule: diagnostic instrumentation or fixes are separate
  Hat 1 changes from any structural refactoring.
- LLMs must not stage, commit or push changes.
- Record R/bnlearn versions, invocation command, flags and environment for
  every experiment.

## Proposed plan

### Phase 0 - Confirm the legacy baseline and historical load

1. Obtain from the user the legacy parallel setup: R/bnlearn versions, date,
   launch method, worker count and job mix, and whether it was the same
   machine and Windows installation.
2. Reconstruct the concurrent job windows at each historical crash time from
   `bnsl.db` provenance timestamps (`started`, `elapsed`) to create
   reproducible "crash window" workloads.
3. Record current versions and package integrity: R 4.5.1, bnlearn 5.0.2,
   library path `C:/dev/r-packages`, R 4.1.2 unusable with current bnlearn.

### Phase 1 - Add safe diagnostics before stress testing

1. Add a separate Hat 1 diagnostic improvement to
   `causaliq-core/src/causaliq_core/r/session.py` so `RRuntimeError` includes
   the Rscript return code and a bounded stdout/stderr tail.  Cover with unit
   tests and document the metadata impact.
2. Enable crash artefact collection for `Rscript.exe`: Windows Error Reporting
   LocalDumps (requires admin/user approval) or ProcDump into a temporary
   folder.  Do not leave this enabled permanently without agreement.
3. Build a temporary stress harness (outside package code) that can launch:
   - separate Python processes, matching the legacy manual-process model;
   - one workflow process with `--threads=N`.
4. Log per-run R/Python RSS, system available/commit memory, CPU load,
   Rscript exit codes and matching Application/System event-log entries.

### Phase 2 - Controlled reproduction and A/B isolation

1. Stress the lightweight formerly-crashing cells (`sachs`, `child`,
   `win95pts`, `hepar2`, `hailfinder`) at increasing concurrency (1, 2, 4, 8,
   12) until 80-90% CPU load is reached.
2. Replay the reconstructed Dec 23 crash windows with the current workflow at
   the same concurrency, then with separate Python processes.
3. Run the same jobs through the legacy code path as a control, including its
   `main.R`/JSON invocation and `debug=TRUE` call.
4. A/B the invocation and data-path differences:
   - stdin `Rscript --vanilla -` versus temporary `.R` script file, with and
     without `--vanilla`;
   - current integer-code CSV + R decoder versus legacy label CSV with
     `read.csv(colClasses="factor", na.strings='*')`; verify factor levels,
     codes and attributes are `identical()` in R;
   - `debug=FALSE` versus `debug=TRUE`;
   - `subprocess.run` versus legacy-style `Popen(shell=True)`/JSON files;
   - current bnlearn install versus clean reinstall of bnlearn 5.0.2 into a
     temporary library;
   - R 4.5.1 versus R 4.6.2 side-by-side, if installation is approved.
5. If the user's legacy runs used an older R/bnlearn stack, recreate that
   stack with a container/conda/Rtools approach and repeat the stress as a
   control.

### Phase 3 - Dump and platform diagnostics

1. If a crash reproduces, capture and analyse a full dump (WinDbg/cdb):
   module, offset and stack in `R.dll`/`bnlearn.dll`; compare with earlier
   offsets (`R.dll` `0x12dc38`, `0x132bea`, `0x132f00`; `bnlearn.dll` `0x8d4e`).
2. Minimise the R script and data to the smallest trigger.
3. If no crash reproduces, compare peak memory and commit pressure between
   the legacy and current paths and test stricter memory admission/lower
   concurrency.
4. Run hardware/OS checks given the bugchecks: Windows Memory Diagnostic or
   MemTest86, BIOS/chipset/driver review, temperature monitoring and inspection
   of existing minidumps if accessible.

### Phase 4 - Fix, mitigation and acceptance

1. Choose the least invasive mitigation supported by the evidence:
   - invocation fix (for example script file instead of stdin, or flags);
   - data/factor construction alignment;
   - memory admission or default concurrency adjustment;
   - R/bnlearn version pinning/upgrade;
   - hardware remediation if indicated.
2. Add a repeatable regression/stress test or documented harness with a
   defined workload, CPU target and duration.
3. Update `workflow_analysis.md` and package documentation with:
   - version support and known crash caveats;
   - reproduction evidence and mitigation;
   - WER dump-capture instructions if needed.
4. Acceptance:
   - native crash either reproduced with actionable stack/exit evidence, or
     ruled out with documented experiments;
   - mitigation validated under stress comparable to the legacy 80-90% CPU
     load with no crashes over the defined run;
   - variable-ordering results remain at zero discrepancies;
   - separate Hat 1 changes pass package gates; user commits.

## Clarifications needed before execution

1. Were the legacy parallel 80-90% CPU runs using R 4.5.1 + bnlearn 5.0.2 or
   an older stack such as R 4.1.2 + bnlearn 4.x? Which date and command?
2. How were those legacy jobs launched (separate Python processes, pytest
   workers, manual scripts) and how many concurrent jobs/networks?
3. Did the BlueScreen bugchecks (`0xBE`, `0x1A`) coincide with workflow runs
   or occur separately? Did legacy parallel runs ever produce bugchecks?
4. Is it acceptable to install side-by-side test tools (R 4.6.2,
   Rtools/conda, ProcDump/WER LocalDumps), and are admin rights available?
5. Is a small `causaliq-core` diagnostic change to capture Rscript return
   codes/stderr acceptable as a separate Hat 1 task?

## Suggested quick start

1. Confirm the legacy-environment answers above, especially R/bnlearn version
   and launch pattern.
2. Implement the `RRuntimeError` exit-code diagnostic and WER dump folder.
3. Run the lightweight crash-cell stress at 1, 2, 4, 8 and 12 concurrent
   processes, comparing legacy invocation, script-file invocation and current
   stdin invocation.
4. Only then move to reconstructed large-job crash windows and longer
   memory/CPU stress.
