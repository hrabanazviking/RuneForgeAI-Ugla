# W16 -- Sweep Configuration + Threshold Derivation (MC9, M5 staging)

Author: MC9-W16, 2026-12-19 ~00:05 EST. Status: STAGING. Light work only:
file reads on this VM and purpleraider, file writes on purpleraider, one
stdlib-Python checker run, one bash source test. No engine runs, no builds,
no GPU work, no sampler runs.

Deliverables (all in ~/src/gufo-f16-bench/memory-campaign/mc9/ on purpleraider):
- sweep.env -- 76 keys, KEY=VALUE, consumable by bash (source) and Python.
- check_config.py -- stdlib-only checker: parses sweep.env, fails on
  missing/duplicate keys, derives T/S, prints the threshold table.
- This file.

## 1. Derivation at CAP_GIB=80 (formulas, not magic numbers)

Formulas (Vince S2.1): R = max(0.12*C, 6 GiB); T = C - R; S = C - 0.04*C.
1 GiB = 2^30 bytes. sweep.env stores ONLY C and the formula constants
(RESERVE_FRAC, RESERVE_MIN_GIB, HARDSTOP_FRAC); R/T/S are computed by
check_config.py / the tracker at whatever CAP is live.

| Quantity | GiB | Bytes (exact) |
|---|---|---|
| C (configured cap) | 80 | 85,899,345,920 |
| R = max(9.6, 6) | 9.6 | 10,307,921,510.4 |
| T = C - R | 70.4 | 75,591,424,409.6 |
| S = C - 0.04*C | 76.8 | 82,463,372,083.2 |

Byte values carry fractional .4/.6/.2 parts because 0.12*C and 0.04*C at
C=80 GiB are not whole bytes; check_config.py computes with exact
fractions (Python fractions.Fraction) and prints them unrounded. Any
consumer comparing in bytes must compare fraction-of-T against the same
rational arithmetic (or compare in GiB), never against a rounded byte
constant copied from this table.

Rung thresholds at CAP=80 (fractions of T=70.4 GiB):

| Threshold | Fraction of T | GiB | Bytes (exact) |
|---|---|---|---|
| WATCH enter (>) | 0.85 | 59.84 | 64,252,710,748.2 |
| WATCH exit (<) | 0.78 | 54.912 | 58,961,311,039.5 |
| SHED_1 enter (>=) | 0.92 | 64.768 | 69,544,110,456.8 |
| SHED_1 exit (<) | 0.82 | 57.728 | 61,984,968,015.9 |
| SHED_2 enter (>=) | 0.95 | 66.88 | 71,811,853,189.1 |
| SHED_2 exit (<) | 0.85 | 59.84 | 64,252,710,748.2 |
| KV fp16->q8_0 | 0.80 | 56.32 | 60,473,139,527.7 |
| KV q8_0->q4_0 | 0.88 | 61.952 | 66,520,453,480.4 |

Alternative triggers (not usage fractions): THRASH >= 50/s sustained 5 s
=> at least SHED_1; EVICT_FAULT >= 3 in 10 s => SHED_2; at SHED_2 the
admission dtype is q4_0 regardless of usage (Vince S2.2/S2.3).

## 2. The live-limit re-read rule (binding)

CAP_GIB=80 is CONFIG -- Volmarr's stepped machine limit as ordered -- not
a measurement. At run time the harness MUST re-read the limit from the
live machine limit and MUST abort the run at preflight (a harness failure,
not a sweep FAIL) if the live value disagrees with CAP_GIB. Encoded in
sweep.env as CAP_GIB + CAP_RECHECK_REQUIRED=1 + CAP_LIVE_LIMIT_PATH.
OPEN ITEM, stated honestly: no source document read for this slice names
the exact file/mechanism that carries the live machine limit, so
CAP_LIVE_LIMIT_PATH is deliberately EMPTY at staging (check_config.py
reports it as UNSET) rather than filled with an invented path. The
runbook/harness owner must set it from the live machine before M5 arms;
preflight fails while it is empty.

## 3. Parameter provenance

| Group in sweep.env | Source |
|---|---|
| Budget formulas + constants | Vince S2.1 |
| Ladder fractions, THRASH 50/s x 5 s, EVICT_FAULT 3 in 10 s, pass-width /2 min 128, micro-batch /2 min 1, WATCH 250 ms sampling | Vince S2.2 |
| KV dtype fractions 0.80 / 0.88, q4_0 at SHED_2 | Vince S2.3 |
| KV shed 1 GiB step + 5 s wait; trim = 1/3 of overage above T | Vince S2.4 / S2.5 |
| All 27 W5 S8 parameters under exact spec names, spec defaults, each commented PROPOSED -- pending MC8 ratification | W5_METRIC_AND_CRITERIA_SPEC.md S8 (THRASH_PER_S and THRASH_SUSTAIN_S live once, in the ladder section, to keep keys unique) |
| Sampler resolution order, planned banked path tools/cache/evict-sampler.sh, fail-preflight-if-absent | W2_SAMPLER_CONTRACT.md S0/S1/S5 |
| LOG_LEVEL=debug (binding; info loses admission lines) | W3_LOG_CONTRACT.md S3 |
| HOST=127.0.0.1 (serve default + proven soak launches); PORT=18746 (soak146 proven; serve default 8080 noted in sweep.env comment) | W1_ENGINE_RUN_RECON.md S5a/S5b |
| FLOCK_PATH=/home/volmarr/src/.gufo-sr-gpu.lock | W1 battery + W2 S1 |
| GGUF_PATH (59,402,710,752 bytes, GGUF v3, verified) | W4_FIXTURE_RECON.md S0 |
| MIN_UPTIME_S=1800, MIN_MEMAVAILABLE_GIB=100 | W16 tasking |
| ABORT_MEM_FLOOR_GIB=30 -- W16 PROPOSAL, not in any source spec | Justification: reuses the one proven headroom gate on this model/box (W1 Q4-060: headroom > 30 GiB at depth and at end); sits below the 100 GiB preflight floor, the gap being the memory the sweep exists to consume. Needs coordinator/MC8 acceptance before it binds a run. |
| Per-depth CONTEXT_*: 40960 for 32768 proven (W1 Q4-055: kCtx=32768+8192); +8192 margin for 131072/262144/524288 DERIVED from that pattern, not separately proven | W1 S4 table; derivation flagged here and in sweep.env |
| YARN_524288=1, all other depths 0 (YaRN only above native 262144) | W1 serve help + Q4-059/060 pattern |

## 4. Checker output (verbatim, run 2026-12-19 on purpleraider)

```
sweep.env OK: 76 keys, 76 required, no duplicates
  NOTE: CAP_LIVE_LIMIT_PATH is UNSET (run-time-resolved placeholder; preflight must resolve it)
  NOTE: EVICT_SAMPLER is UNSET (run-time-resolved placeholder; preflight must resolve it)

Budget at CAP_GIB=80 GiB (R = max(0.12*C, 6 GiB); T = C - R; S = C - 0.04*C):
  C (configured cap)                        80.0000 GiB        85899345920 bytes
  R (driver reserve)                         9.6000 GiB      10307921510.4 bytes
  T (target; thresholds are fractions of T)    70.4000 GiB      75591424409.6 bytes
  S (hard stop; never allocate past)        76.8000 GiB      82463372083.2 bytes

Ladder thresholds (fractions of T):
  WATCH enter  (> WATCH_ENTER_FRAC*T)    frac=0.85     59.8400 GiB      64252710748.2 bytes
  WATCH exit   (< WATCH_EXIT_FRAC*T)     frac=0.78     54.9120 GiB      58961311039.5 bytes
  SHED_1 enter (>= SHED_1_ENTER_FRAC*T)  frac=0.92     64.7680 GiB      69544110456.8 bytes
  SHED_1 exit  (< SHED_1_EXIT_FRAC*T)    frac=0.82     57.7280 GiB      61984968015.9 bytes
  SHED_2 enter (>= SHED_2_ENTER_FRAC*T)  frac=0.95     66.8800 GiB      71811853189.1 bytes
  SHED_2 exit  (< SHED_2_EXIT_FRAC*T)    frac=0.85     59.8400 GiB      64252710748.2 bytes
  KV fp16->q8_0 (KV_DTYPE_Q8_FRAC*T)     frac=0.80     56.3200 GiB      60473139527.7 bytes
  KV q8_0->q4_0 (KV_DTYPE_Q4_FRAC*T)     frac=0.88     61.9520 GiB      66520453480.4 bytes

Triggers: THRASH >= 50/s for 5 s => at least SHED_1; EVICT_FAULT >= 3 in 10 s => SHED_2; admission dtype at SHED_2 = q4_0
Depths: 32768,131072,262144,524288 (labels 32k,128k,262k,500k); native context 262144; yarn flags: 32768=0 131072=0 262144=0 524288=1
Gates: MIN_UPTIME_S=1800 MIN_MEMAVAILABLE_GIB=100 ABORT_MEM_FLOOR_GIB=30 FLOCK_PATH=/home/volmarr/src/.gufo-sr-gpu.lock
W5 parameters: PROPOSED -- pending MC8 ratification (verdicts from them must be labelled UNRATIFIED_PARAMETERS)
EXIT=0
```

Bash consumption also verified: `source sweep.env` succeeds and yields
CAP_GIB=80, DEPTHS=32768,131072,262144,524288, RISE_FACTOR=2.0 and the
GGUF_PATH above (run 2026-12-19 on purpleraider).

## 5. Open items for the coordinator

1. CAP_LIVE_LIMIT_PATH is empty by design (see S2) -- the live-limit
   source must be named from the machine before M5 arms.
2. EVICT_SAMPLER is empty by design: the sampler has NOT landed (W2 S0:
   planned tools/cache/evict-sampler.sh in MC1's not-yet-existing
   gufo-m1-evict worktree). Preflight must fail until the resolved path
   exists.
3. ABORT_MEM_FLOOR_GIB=30 and the derived +8192 contexts for depths
   above 32768 are W16 proposals/derivations, flagged in sweep.env;
   they bind no run until accepted.
4. All W5 S8 defaults remain PROPOSED pending MC8 ratification (R8);
   sweep.env carries the ratification warning per key.
