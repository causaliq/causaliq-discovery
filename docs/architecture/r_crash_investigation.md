# Native R crash investigation

Investigation of the native `Rscript.exe` crashes observed during the
variable-ordering replication runs of December 2026.  The record is kept
here so that the evidence survives the Windows event log and error
reporting stores, which roll over.

## Status

| Item | State |
|---|---|
| Crash evidence captured | Complete for the retained event-log window |
| Root cause | Kernel dumps show hardware-class single-bit PTE corruption |
| Reproduction | Not achieved since 2026-12-23 |
| Diagnostics | Added to `causaliq-core` (`run_r_script`) |
| Stack escrow | R 4.5.1 and bnlearn 5.0.2 recorded in `third-party-binaries` |
| Kernel dumps | Analysed with WinDbg 1.2612.1001.0 (`cdb.exe` 10.0.29708.1000) |

## Environment

| Item | Value |
|---|---|
| R | 4.5.1 (2025-06-13), ucrt, `Rscript.exe` 4.51.22770.0 |
| bnlearn | 5.0.2 (`Depends: R (>= 4.4.0)`, `GPL (>= 2)`) |
| R library | `C:/dev/r-packages`, then `R-4.5.1/library` |
| Locale | `English_United Kingdom.utf8` |
| Invocation | `Rscript --vanilla -` with the script on stdin |
| Legacy entry point | `CAUSALIQ_R_SCRIPT` also points at R 4.5.1 |
| OS | Windows 11 Pro, x64 |
| Host | x64 workstation, 24 logical processors, 64 GB non-ECC memory at 2133 MT/s |
| Windows memory errors | None logged (no WHEA-Logger events) |
| User library | Holds a mix of build vintages: `Matrix` 1.3-4, `graph`, `rjson` and Bioconductor packages were built for R 4.1.x and shadow the copies bundled with R 4.5.1 |
| Error reporting | `LocalDumps` key present but empty; no debugger installed |

The retained Application event log begins on 2026-12-15 22:13, so no
earlier history is available.

The user library `C:/dev/r-packages` is worth cleaning before further
experiments: it comes first on `.libPaths()`, so packages built for R
4.1.2 (for example `Matrix` 1.3-4) take precedence over the copies that
ship with R 4.5.1.  `bnlearn` does not load those packages on the `hc`
path, so they are not implicated in the crashes, but they are a latent
hazard for any path that does load them.

## Confirmed crashes

Between 2026-12-17 15:50:42 and 2026-12-23 11:49:11 the Application log
contains 62 `Application Error` events for `Rscript.exe`, all exception
code `0xc0000005` (access violation), all with `bnlearn.dll` loaded, and
all with a matching report in
`C:\ProgramData\Microsoft\Windows\WER\ReportArchive\AppCrash_Rscript.exe_*`.

| Module | Fault offset | Count | Enclosing exports |
|---|---|---|---|
| `R.dll` | `0x132f00` | 43 | `R_BadLongVector` .. `Rf_allocSExp` |
| `R.dll` | `0x12dc38` | 10 | after `SET_STRING_ELT`, before `SET_VECTOR_ELT` |
| `bnlearn.dll` | `0x8d4e` | 4 | `fill_2d_table` .. `refill_2d_table` |
| `R.dll` | `0x131c03` | 1 | `R_BadLongVector` .. `Rf_allocSExp` |
| `R.dll` | `0x132bca` | 1 | `R_BadLongVector` .. `Rf_allocSExp` |
| `R.dll` | `0x132bea` | 1 | `R_BadLongVector` .. `Rf_allocSExp` |
| `R.dll` | `0x1342d9` | 1 | `R_BadLongVector` .. `Rf_allocSExp` |
| `R.dll` | `0x12dbf1` | 1 | after `SET_STRING_ELT`, before `SET_VECTOR_ELT` |

The offsets were resolved against the export tables of the installed
binaries.  The dominant site sits in R's allocator and string-buffer
region: the code around `0x132f00` calls `ALTREP_LENGTH`, and
`R_AllocStringBuffer` and `R_FreeStringBuffer` are exported immediately
before it.  The `bnlearn.dll` site is inside `fill_2d_table`, which fills
a contingency table while scoring discrete data.

No `Rscript` Application Error event occurred before 2026-12-17 15:50 or
after 2026-12-23 11:49, including throughout the sequential rerun queue
that completed on 2026-12-24 05:04.

One unrelated crash falls in the same window: `python.exe` in
`python312.dll` at offset `0x7ac3`, 2026-12-23 17:59:40.

## Kernel bugchecks

| Time | Code | Parameters |
|---|---|---|
| 2026-12-17 14:21:55 | `0x1A` MEMORY_MANAGEMENT | `0x41792`, `0xffffd480ea0ac7c0`, `0x100000000000`, `0x0` |
| 2026-12-17 22:31:20 | `0xBE` write to read-only memory | `0xffffe4b00f6d4e98`, `0x8a000000b7700121`, `0xffffbc8275a4f010`, `0xa` |
| 2026-12-19 00:21:15 | `0xBE` write to read-only memory | `0xffffd630131d2e98`, `0x8a000000b7a00121`, `0xffff9d0dbdccf010`, `0xa` |

The first parameter of `0x1A` is the `0x41792` subtype: a page table
entry or the working set list is corrupt.  Both `0xBE` events fault at
the same page offset (`...e98`) with near-identical page table entry
values, which indicates a repeating pattern rather than independent
random faults.

Kernel small memory dumps were written to `C:\Windows\Minidump` and
copied, together with the debugger transcripts, to the local git-ignored
folder `causaliq-research/scratch/crash-evidence/`.  The dumps, their
hashes and a fuller copy of this record (including the host inventory)
are kept locally there and not in version control.

`CrashDumpEnabled` is 3 (small memory dump) with `AutoReboot` enabled,
so the minidumps are the only kernel forensic artefacts that exist.

### Debugger analysis

Each dump was analysed on 2026-12-27 with `cdb.exe` (WinDbg
1.2612.1001.0, engine 10.0.29708.1000) and `!analyze -v` against the
Microsoft symbol server.

| Bugcheck | Failure bucket | Module / image | Process | Kernel path |
|---|---|---|---|---|
| `0x1A` 2026-12-17 14:21:55 | `MEMORY_CORRUPTION_ONE_BIT` | `hardware` / `memory_corruption` | `Rscript.exe` | `NtTerminateProcess` .. `MmCleanProcessAddressSpace` .. `MiDeleteVad` .. `MiDecommitHandlePageFileFormatPte` |
| `0xBE` 2026-12-17 22:31:20 | `AV_nt!MiRaisedIrqlFault` | `nt` / `ntkrnlmp.exe` | `Rscript.exe` | `NtFreeVirtualMemory` .. `MiDeleteVad` .. `MiDeleteVa` .. `MiTerminateWsle` .. `KiPageFault` .. `MiRaisedIrqlFault` |
| `0xBE` 2026-12-19 00:21:15 | `AV_nt!MiRaisedIrqlFault` | `nt` / `ntkrnlmp.exe` | `Rscript.exe` | same as above |

Findings:

- The `0x1A` dump reports a corrupt page table entry whose value is
  `0x0000100000000000` - one bit set (bit 44) in an otherwise empty PTE.
  WinDbg classifies it as `MEMORY_CORRUPTOR: ONE_BIT` with
  `MODULE_NAME: hardware` and `IMAGE_NAME: memory_corruption`, the
  signature of a bit flip rather than a software fault.
- Both `0xBE` dumps faulted in the kernel's page-table teardown path while
  an `Rscript.exe` process was calling `VirtualFree`; the PTE contents
  recorded in each (`0x8a000000b7700121` and `0x8a000000b7a00121`) share
  the same shape, differing only in the low PFN bits, which points to a
  page-table inconsistency rather than an independent random fault.
- All three bugchecks occurred in the context of an `Rscript.exe` process
  (one exiting, two releasing virtual memory).  The kernel was updating
  that process's page tables in each case.


## Withdrawn baseline claim

The earlier statement that the legacy code ran as parallel processes at
80-90 % CPU without crashes was withdrawn by the author on 2026-12-27:
that load was achieved with other experiments, not with this set of
runs, which is unusual in using sample sizes of 10,000,000 rows.  No CPU
target is therefore set for reproduction, and the legacy comparison is
no longer treated as a known-good high-load control.

A related observation remains: `CAUSALIQ_R_SCRIPT` is set machine-wide
to `C:\Program Files\R\R-4.5.1\bin\Rscript.exe`, so legacy runs on this
machine used the same R and bnlearn versions as the current workflow.

## Hypotheses

| # | Hypothesis | Evidence for | Evidence against | Discriminating test |
|---|---|---|---|---|
| H1 | Machine-level memory corruption (DIMM, firmware, memory controller or kernel driver) | WinDbg classifies the `0x1A` dump as `MEMORY_CORRUPTION_ONE_BIT` with `MODULE_NAME: hardware`; both `0xBE` dumps fault in page-table teardown of an `Rscript.exe` process; an unrelated `python312.dll` crash in the same window; 62 crashes in two days at modest concurrency; no crash after 12-23 | Crash sites concentrate on two R.dll offsets and one bnlearn.dll offset | Memory diagnostic; BIOS update; re-run the workload after remediation |
| H2 | Unchecked allocation failure under commit pressure | Large discrete runs are memory hungry; the fault address is absent from the WER signature, so a null dereference is possible | Commit exhaustion normally surfaces as an R error, not an access violation; kernel bugchecks remain unexplained | Measure estimated versus actual RSS; lower the admission budget and retry |
| H3 | Deterministic R or bnlearn defect | `fill_2d_table` is a plausible out-of-bounds site; bnlearn 5.0.2 predates 5.1 to 5.3 | Every previously failing cell re-ran `ok` with SHD 0 on the same stack | Re-run the exact crash cells repeatedly; minimal R trigger |
| H4 | Invocation or data-path differences (`stdin` script, `--vanilla`, factor decoding, `debug`) | These are the documented differences from the legacy path | R process hygiene does not usually produce kernel bugchecks | A/B the invocation and data paths |

The kernel dumps support H1 directly: all three bugchecks occurred while
the kernel was updating the page tables of an `Rscript.exe` process, and
the `0x1A` dump is a single-bit PTE corruption classified as hardware.
Nothing in the dumps implicates H2 or H3, but the user-mode crashes left
no dumps and remain unexplained at that level.

## Diagnostics added to the code

A separate change in `causaliq-core` makes a native crash visible without
a dump: `run_r_script` now reports the process exit code and a bounded
tail of the captured output in the `RRuntimeError` message, names known
Windows exception codes, and exposes the code as the exception's
`returncode` attribute.  A crash therefore appears as

```text
Rscript exited with code 3221225477 (0xC0000005 access violation)
```

rather than as the empty message recorded on 2026-12-17.  The message is
also what the workflow cache stores as failure metadata, so entries
written by earlier versions may be discarded and regenerated.

See `causaliq-core/docs/architecture/r_integration.md`, section
*Native crash diagnostics*.

## Collecting the evidence

The following commands reproduce the evidence above; all are read-only.

```powershell
# Crash events with faulting module and offset
Get-WinEvent -FilterHashtable @{LogName='Application'; ProviderName='Application Error'; StartTime='2026-12-01'} |
    ForEach-Object { $_.TimeCreated; $_.Message }

# Kernel bugchecks and unexpected shutdowns
Get-WinEvent -FilterHashtable @{LogName='System'; Id=41,1001,6008; StartTime='2026-12-01'}

# Archived WER reports and minidumps
Get-ChildItem 'C:\ProgramData\Microsoft\Windows\WER\ReportArchive' -Directory |
    Where-Object { $_.Name -match 'Rscript' }
Get-ChildItem 'C:\Windows\Minidump' | Select-Object Name, Length, LastWriteTime

# Minidump analysis (WinDbg package, Microsoft symbol server)
$cdb = Get-ChildItem 'C:\Program Files\WindowsApps\Microsoft.WinDbg_*\amd64\cdb.exe'
& $cdb[0].FullName -z <dump> `
    -y 'srv*C:\dev\tmp\sym*https://msdl.microsoft.com/download/symbols' `
    -c '!analyze -v; q'
```

## Experiment log

Each entry records the command, the environment and the outcome; the
rule for every experiment is that no result or cache used by the paper
is modified.

| Date | Experiment | Settings | Outcome |
|---|---|---|---|
| 2026-12-27 | Evidence capture (event log, WER, minidumps, hardware) | Read-only | 62 crashes and 3 bugchecks recorded; dumps preserved |
| 2026-12-27 | `run_r_script` diagnostics (`causaliq-core`) | Hat 1 change, `check_ci.py --ci` | Gate passed, 1564 tests, 100 % coverage |
| 2026-12-27 | Stack escrow metadata (`third-party-binaries`) | R 4.5.1, bnlearn 5.0.2 | Hashes recorded; installer MD5 matched CRAN |
| 2026-12-27 | Minidump analysis | WinDbg `cdb.exe` `!analyze -v`, symbol server | `0x1A`: `MEMORY_CORRUPTION_ONE_BIT`, hardware.  `0xBE` x2: `AV_nt!MiRaisedIrqlFault`.  All three: `Rscript.exe` |
| | Memory diagnostic | MemTest86, 4 or more passes | Pending |
| | Replay of crash-window workload | Concurrency reconstructed from `bnsl.db` | Pending |

## Next steps

1. Run a memory diagnostic (MemTest86, at least four passes) and update
   the board firmware; the hardware path is now the primary mitigation
   rather than a preamble.
2. Choose the hardware remediation from the results (reseat or replace a
   memory module, or keep the firmware fix) and re-run the affected
   workload afterwards.
3. Reconstruct the concurrency of the December crash windows from the
   workflow cache and replay them, measuring CPU and memory rather than
   imposing a target load.
4. Rebuild or remove the R 4.1.x-era packages in `C:/dev/r-packages` so
   the library matches the R 4.5.1 installation.

