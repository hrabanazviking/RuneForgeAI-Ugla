# MC4-W17 — Integration Battery (short on-box record)

Worker MC4-W17, coordinator MC4, mandate M4 (runtime pressure governor).
Canonical full deliverables (brief paths, Muse workspace):
  hidden_files/mc4-recon/W17-battery-plan.sh  (runnable battery script)
  hidden_files/mc4-recon/W17-battery.md       (full record)

## Verdict 2026-12-19 ~00:05 EST: NO RUN EXECUTED
- Gate CLOSED at every check: box booted 2026-12-18 23:44:36 EST;
  up 17/18/19/20 min at 00:02/00:03/00:04/00:04 EST (need >=30, opens ~00:14:36).
  Load calm (1-min <=1.12), MemAvailable 119,354,932-119,596,664 kB (>100 GiB OK),
  GPU flock free at 00:02 and 00:04. Uptime alone held the gate.
- W14 branch yrsa/mc4-governor-wiring NOT landed: git ls-remote fork empty
  (checked 00:02 and 00:04 EST); no yrsa/mc4-* branch on fork at all.
  W10-W13 local branches all at base f8f66f7a, no commits. No governor code
  or tests at base (grep governor in tests/ src/mem src/sched src/cli/serve: none;
  src/mem/pressure_contract.hpp absent).
- No build/test/GPU/soak/model load attempted. No green run claimed.

## Battery plan (script, when gate opens AND wiring lands)
- Worktree ~/src/gufo-mc4-w17-battery; script checks out yrsa/mc4-governor-wiring,
  holds flock ~/src/.gufo-sr-gpu.lock for the whole run, re-checks gate itself
  (exit 2 gate closed, 3 branch not landed, 4 W8-contract/no-governor-tests,
  5 build fail, 6 test fail).
- Nix: nix --extra-experimental-features 'nix-command flakes' develop . -c bash -c
  with cmake --preset cpu-test; build -j 6 -- -k 0; ctest --test-dir build/cpu-test.
  CPU preset only. No GPU battery, no soak, no model load.
- Neighbours: mem_ledger_test mem_state_declaration_test mem_remap_barrier_test
  mem_boundary_test sched_policy_test sched_boundary_test
  sched_chunked_prefill_test sched_admission_policy_test
  text_generation_scheduler_test text_model_runner_test component_text_cache_test
  ext_runtime_neutral_contracts_test
- Governor tests: discovered via ctest -N regex
  governor|psi|headroom|pressure_rung|pause_wait|state_wait_bound|memory_budget|host_sampler
  (incl. mem_governor_test if registered); none found => exit 4, never green.
- W8 joint design checks before build: src/mem/pressure_contract.hpp present,
  namespace gufo::mem, kPressureContractVersion=1, PressureRung/PsiSnapshot/
  HeadroomSnapshot/LadderOutput/RungPublication, includes only chrono/cstdint/
  optional; MemoryGovernorConfig defaults refresh_interval_ms=250,
  hysteresis_dwell_ms=3000 (gated), budget R=max(0.12C,6GiB) T=C-R S=C-0.04C
  (C=80GiB: R=9.6 T=70.4 S=76.8 GiB).

## BATTERY HOLD — coordinator order 2026-12-19 ~00:08 EST
DO NOT EXECUTE against any wiring/governor branch until MC4 confirms
W19 Pass 1 blockers are closed (W19-review.md, ~00:05 EST). Fixes routed W10-W15:
 B1 two colliding rung machines (W12 PressureGovernor vs MC5 PressureLadder)
 B2 W12 usage clamp [0,1] destroys hard stop S; no admission_hold at >=S
 B3 W13 pause bound defaults ON (30000) even when budget knob unset
 B4 W12 THRASH sustain gap-blind; own test pins it; dead feed never expires
 B5 W12 governor data race: unsynchronised state, tripwire mutates off-thread
A green run against the pre-fix two-machine state would prove nothing and
would have to be re-run. Gate + branch-landing conditions still also apply.
Full hold text: workspace hidden_files/mc4-recon/W17-battery.md.
