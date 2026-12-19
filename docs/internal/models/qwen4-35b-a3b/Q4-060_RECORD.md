# Q4-060 — Long-context soak at full 1M depth — RECORD (P7-C11, 2026-12-18)

## VERDICT: GATE FAILED — the soak's named assertion does not hold at full 1M depth

This is a failed-gate verdict slice, banked with full evidence.
It is NOT a pass and is not softened into one. Phase 7 does NOT
close at 60/72 on this record; the branch banks the verdict and
the integration decision is the next coordinator's call (see
P7C11_PHASE7_CLOSE_RECORD.md).

Based on fork main f8f66f7aab00c0ee6f784082bd30a8d5d289266e
(59/72). Slice: tests/families/qwen/qwen4exp/long_context_soak_test.cpp
(new) + CMakeLists.txt gate registration (qwen4exp.long_context_soak),
per P7C7_PHASE7_STAGING_Q4060.md / P7C9_PHASE7_CONTINUATION_RECORD.md §3:
measurements only, on the real Heretic Q8_0 GGUF. Banked to branch
yrsa/q4-060-long-context-soak ONLY — NOT pushed to main.

## Battery (the run that produced this verdict)
- Battery: ~/src/gufo-f16-bench/qwen4/p7c9-q4060/battery.sh,
  launched detached by P7-C10 at 2026-12-18T20:43 EST on
  purpleraider (boot 20:12, up 1h11 at keeper check 21:24,
  MemAvailable 120,441,072 kB then; 121,063,700 kB sampled
  in-test before load). P7-C11 read it to completion; NO second
  heavy run was started. BUILD_EXIT=0 2026-12-18T20:43:17-05:00.
- Result (p7c9-q4060/battery.log + LastTest.log, on disk):
  33/35 passed (94%), CTEST_EXIT=8 at 2026-12-18T21:25:52-05:00,
  total test time 2554.54 s. Exactly two failures:
  (1) qwen4exp.q4_artifact — Q4-053's banked Q4_K
      LOAD_ADMISSION verdict, by design;
  (2) qwen4exp.long_context_soak — THIS slice's verdict, below.
- History (honest): the first launch of this battery was
  killed mid-soak by the purpleraider reboot at 20:06 EST
  (P7-C9 record §2); this relaunch ran to completion on the
  same box with no further reboot.

## The soak gate, as it ran (LastTest.log test 279/441)
qwen4exp.long_context_soak ***Failed 557.76 sec. Prints, verbatim:
  mem_available_kb_before_load=121063700
  mem_available_kb_after_load=81513456
  ledger_resident_bytes=37279605248 load_delta_kb=3.95502e+07
  mem_available_kb_after_create_1m=80507024
  accounting create_1m_delta_kb=1.00643e+06
  ledger_session_bytes native262144=6363853864 at1048576=24634242088
  soak_prefill tokens=1048512 sync_seconds=555.14 prefill_tps=1888.73 mem_available_kb_at_depth1048512=54674920
  accounting at_depth1048576_delta_kb=2.68385e+07
  FAIL: resident step at full 1M depth is pass-width-sized (< 24 GiB), not depth-sized

Checks that PASSED before the failing assertion (in gate order):
YaRN factor 4.0 at 1,048,576; Model::Load at 1M context;
ResidentBytes 37,279,605,248 B > 30 GiB; measured load delta
39,550,244 kB within 20% of the ledger; session creation at the
1,048,576 window cost 1,006,432 kB < 4 GiB (demand mapping);
SessionBytes pinned EXACTLY to Q4-059's prints (native
6,363,853,864 B; 1M 24,634,242,088 B); full-depth prefill rate
1,888.73 tok/s > 400 tok/s floor (1,048,512 tokens synced in
555.14 s).

## The failing assertion, in numbers
at_depth delta = mem_after_load - mem_at_depth
  = 81,513,456 - 54,674,920 = 26,838,536 kB (~25.60 GiB),
against the gate's bound of 24 GiB (25,165,824 kB): the resident
growth at full depth EXCEEDS the pass-width bound by
1,672,712 kB (~1.60 GiB). The resident step at full 1M depth is
DEPTH-SIZED, not pass-width-sized.
Headroom at depth was still ample (54,674,920 kB MemAvailable,
~52 GiB) — the machine did not run out of memory; the gate's
sizing assertion is what failed.

## What did NOT run (no numbers exist — not estimated, not invented)
The failing Require throws, aborting the gate at assertion (a).
Legs (b) sustained decode (512 tokens in 8 blocks, MemAvailable +
tok/s time series, creep check) and (c) split-vs-whole byte-identity
at full depth + the capitals-pattern probe therefore produced NO
measurements in this run. Any future claim about soak creep,
sustained decode rate, or full-depth fidelity needs a new gate
run; this record makes none.

## What it means
Q4-059's FEASIBLE-WITH-CONDITIONS rested on a real Sync at
409,600 depth where the at-depth step measured 14.0 GB and was
pass-width-sized. At the full 1,048,512 depth that property does
NOT hold: residency grows with depth to ~25.6 GiB over the loaded
state, consistent with the ledger's own depth-linear SessionBytes
(24,634,242,088 B at 1M vs 6,363,853,864 B native). Q4-059's
condition is therefore NOT retired by Q4-060 — at full 1M depth
the resident step is sized by depth, not by pass width. Full-depth
1M operation remains memory-feasible on this box (headroom
~52 GiB at depth, prefill 1,888.73 tok/s), but it must be planned
as depth-sized residency, and the < 24 GiB pass-width claim from
the 409,600 measurement must not be extrapolated to 1M.

## Founder-gated items untouched
F16-183 default rung, F16-182 resident execution, Qwen4
fine-tune: untouched. Resident services untouched.
