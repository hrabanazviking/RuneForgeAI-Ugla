# M1 — evict-sampler — RECORD (MC1, 2026-12-19)

Branch yrsa/m1-evict-sampler, script tip
0fda1546d7552f1b99b77ca98c9c2a7debcbb725 ("M1 D-2 fix:
fork-free /proc-scan auto-detect in evict-sampler"), on top of
98117b85 (initial sampler). Slice file (only code file):
tools/cache/evict-sampler.sh (479 lines, read-only 1 Hz bash,
builtins-only hot loop). Banked to branch
yrsa/m1-evict-sampler only — NOT merged to main
(integration is MC10's).

## What was built — provenance (read this first)
This is a HOUSE implementation of Vince's sampler spec.
Vince's header, usage text and column list are reproduced
verbatim in the script header (harvested 2026-12-18, per the
header note in tools/cache/evict-sampler.sh). The
implementation is ours, written for this slice. No line of
Vince's code is claimed, and none is his: the spec is his,
the code is the house's.

## Columns — 32, not 37
The sampler emits exactly 32 columns, in spec order
(header string in tools/cache/evict-sampler.sh, and header
row of the proof CSV). An early count of "37" was a
miscount and is corrected here: 32 is the true count,
verified in the proof by an independent field count —
every one of the 1008 proof data rows has exactly 32
fields ({32: 1008}, W14 grading).

Sources per column family (from the sampler source):
- card1 sysfs — /sys/class/drm/card1/device/ (first card*
  device exposing mem_info_gtt_used; card1 on purpleraider):
  mem_info_gtt_used, mem_info_vis_used, mem_info_gtt_total,
  mem_info_vis_total, vram_used (mem_info_vram_used),
  vram_total (mem_info_vram_total), gpu_busy_pct and
  gpu_busy_percent (both from gpu_busy_percent). Derived
  per-second cells gtt_used_per_s / vis_used_per_s are
  deltas of the sysfs absolutes over the tick interval.
- /proc/vmstat — minor_faults_per_s (pgfault delta/s) and
  major_faults_per_s (pgmajfault delta/s); first-tick deltas
  are unavailable (no prior sample), live from tick 2.
- per-process /proc/<pid>/smaps_rollup (fallback smaps):
  pss_kb (Pss), rss_kb (Rss), anon_kb (Anonymous),
  anon_hugepages_kb (AnonHugePages, with /proc/<pid>/status
  fallback), thp_anon_kb, thp_shmem_kb (ShmemPmdMapped).
  Target is pinned with -p <pid> in the proof, or
  auto-detected by exact comm "gufo" (D-2, below).
- KFD/SVM debugfs — the 13 columns listed next.

The 13 KFD/SVM columns are unavailable on kernel
7.3.0-15-generic BY DESIGN (counters absent on this
kernel; probe paths for combined amdgpu_svm_stats /
kfd svm_stats and per-key debugfs files are coded for a
future kernel, and a missing counter emits "unavailable"
rather than aborting): cols 6-9 evict_count_per_s,
restore_count_per_s, restore_pages_per_s,
evict_pages_per_s; cols 21-22 restore_calls_per_s,
evict_calls_per_s; cols 25-27 kfd_svm_range_count,
kfd_svm_restore_calls_per_s, kfd_svm_evict_calls_per_s;
cols 29-32 kfd_svm_range_restore_work,
amdgpu_gem_userptr_count, amdgpu_gem_userptr_bytes,
kfd_svm_range_restore_work_per_s. In the proof all 13 are
"unavailable" in 1008/1008 rows, as expected (W14).

## Checks
- Fixture battery: PASS on both fixture roots rootA and
  rootB (EVICT_SAMPLER_ROOT test hook). rootB re-check
  after D-2 (-p 4242, 4 ticks): tick-1 row identical to
  the pre-fix reference, 18 unavailable at the expected
  positions (script-tip commit message, verified from
  git log in the worktree).
- Review: SHIP-WITH-FIXES, 41 / 3 / 5 (pass / fix /
  note counts as recorded by the review). D-1 ruled
  runner-side: the sampler is stopped with SIGTERM,
  never SIGINT (a backgrounded sampler from a
  non-interactive shell does not stop on SIGINT) — the
  runner implements TERM and confirms the
  "# evict-sampler stop" line. D-2 FIXED in 0fda1546:
  fork-free /proc-scan auto-detect (no pgrep forks per
  targetless tick; bash-builtin glob + comm read, exact
  match, lowest PID wins, starttime pinned).
- CPU: targetless idle sampler cost fell from ~3.7% of
  one core (pgrep version, W11 spot) to 1.30% (D-2 final:
  39 ticks / 100 Hz / 30.007 s wall, sampler /proc stat
  utime+stime) — under the <2% F4 budget. Rows still
  32 fields, TERM stop exit 0.
- Idle self-run (98117b85): 12 data rows x 32 fields,
  GTT total 85899345920, per-process cells unavailable
  (no gufo running), bash -n OK.

## Proof — 262k depth_slope run (W14, graded independently)
Runner: ~/src/gufo-f16-bench/m1-evict-sampler/run-proof.sh
(bench dir, NOT in this repo). Engine: banked
qwen4exp_depth_slope_test (Q4-058), real Heretic Q8_0
GGUF, genuine 262,144-token prefill (prefill/Sync only;
no decode-at-262k is claimed).
- Engine exit 0, wall 1008 s, "21 checks passed";
  sampler stopped with SIGTERM, SAMPLER_EXIT=0,
  start/stop lines present in sampler.log (W14 run.log).
- CSV: ~/src/gufo-f16-bench/m1-evict-sampler/proof-262k.csv
  cited by path here, NOT committed (house pattern:
  raw proof stays in gufo-f16-bench/). 1009 lines =
  1 header + 1008 data rows, 2026-12-19T00:30:59-0500
  to 2026-12-19T00:47:46-0500 (1007 s at 1 Hz); every
  row exactly 32 fields; mem_info_gtt_total constant
  85899345920 in all 1008 rows.
- mem_info_gtt_used: start 1,957,814,272 -> peak
  52,074,893,312 (first reached 00:46:12, held to the
  last row); growth 50,117,079,040 B (~46.7 GiB).
- Engine ledger at depth 262,144: session bytes
  6,363,853,864 B — matching Q4-058's SessionBytes at
  262,144 exactly (Q4-058_RECORD.md). pss_kb / rss_kb
  numeric in 1008/1008 rows.
- Crash gates held (runner gate checks, pre-flock and
  re-checked inside the flock): up 46 min (>= 1800 s),
  MemAvailable 118,160,012 kB (> 104,857,600 kB),
  GTT total 85899345920 (exact), load 3.67 (< 4);
  GPU flock ~/src/.gufo-sr-gpu.lock held for the whole
  run. One attempt, no crash.
- Runner defect (bench file, not this repo): the
  runner's post-run summary awk was broken by
  over-escaped quotes, falsely recording gtt min/max
  none, fields_ok=0, summary_fail=1 after the successful
  run. Fixed 2026-12-19 by W15 (summary section quoting
  only; sha256 5b92ca2b... -> ba4df9e8...); verified
  standalone against proof-262k.csv WITHOUT re-running
  the proof: rows=1008, fields_ok=1, gtt min
  1957814272 / max 52074893312 — matching W14's
  independent grading. The defect never affected the
  sampler, the CSV, or the proof's validity.

## Verdict
M1 PASSES: a house-built, read-only 1 Hz evict sampler
emitting Vince's 32-column spec verbatim, fixture battery
PASS, review fixes banked (D-2 in code, D-1 in the
runner), CPU 1.30% under budget, and a real 262k proof:
1008 rows x 32 fields, GTT used 1,957,814,272 ->
52,074,893,312, session bytes 6,363,853,864 matching
Q4-058, all crash gates held, 13 KFD/SVM columns
unavailable by design on kernel 7.3.0-15-generic.
Evidence: ~/src/gufo-f16-bench/m1-evict-sampler/
{proof-262k.csv, run.log, sampler.log, runner.out} on
purpleraider (not committed).
