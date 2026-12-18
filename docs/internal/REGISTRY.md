# REGISTRY — Gufo F16 / Ugla campaign remainder registry (F16-181)

**Slice:** F16-181 (Phase 11 — remainder registry). **Date:**
2026-12-11 (EST). **Gate:** no silent remainders; every open
entry carries an owner-agnostic re-open trigger — a concrete
condition anyone can check, never a person's name.

**Method:** CAMPAIGN_STATE.md swept in full for remainder /
carried / OPEN / owed / gap / deferred items, plus the roadmap
Phase 11 + Phase 12 sections, CLAIM_AUDIT.md, LESSONS.md, the
F16-176 Phase 10 remainder list (R1–R8), the F16-144 Phase 8
remainder list (all 10), the F16-100 / PREFILL_SHAPES_FINAL
fallback lists, and the individual slice records named per
entry. Every entry below was verified against its cited record
on disk. Items a later slice closed are NOT dropped silently —
they stand in §3 with the closing slice cited.

**Counts: 34 entries (§2), of which 9 still open; 33
closed entries (§3).**
(Bookkeeping note, 2026-12-13: closures since compilation —
REG-002 closed in place 2026-12-12 (CLS-009) and REG-001
closed in place 2026-12-13 (CLS-010). The Gemma4 road
(GEM-00…GEM-12, 2026-12-13, under Volmarr's blanket go for
the four Ugla roadmaps) then worked the live list: REG-003
marked closed (CLS-011) and 17 further entries closed
(CLS-012…CLS-028); REG-005 and REG-033 were narrowed in
place (part-closed). §2 now holds 14 still-open entries;
§3 holds 28 closed entries.)
(Bookkeeping note, 2026-12-13, GEM-09 completion: the
GEM-09 second dispatch closed the four items its first
attempt left open — REG-014 (CLS-029), REG-028 (CLS-030),
REG-032 (CLS-031, by design citation) and REG-033(b)
(CLS-032; REG-033 is now fully closed). §2 now holds 10
still-open entries; §3 holds 32 closed entries.)
(Bookkeeping note, 2026-12-13 22:03 EST, Gemma4 keeper:
REG-016 closed by time (CLS-033) — the F16-045R rollback
window closed by its clock at 2026-12-13 22:03 EST,
verified live on purpleraider at 22:03:32 EST (resident
supervisor pid 3207193 alive, never touched; drop-in
60-f16-045r.conf still present, no rollback executed, no
work owed). §2 now holds 9 still-open entries; §3 holds
33 closed entries.)

Status vocabulary: OPEN = work owed, no slice currently owns
it. SCHEDULED = a named roadmap slice owns it. TIME-BOUND =
closes or expires by a stated clock/check, not by work.
STANDING = a documented pre-existing/allowed condition that
must be re-verified, not assumed gone, at each battery.

---

## 1. The two wounds — owned by Phase 12 (pointers, not duplicates)

Phase 12 (Volmarr's order, 2026-12-08) heals the two Phase 8
wounds AFTER Phase 11. The registry entries REG-002 and
REG-003 below point at F16-187 / F16-188; the healing work
itself is those slices', not this registry's.

## 2. Open remainders

### REG-001 — F16-172 vision gate FAIL (red case), bisect owed
- **What:** the standing vision door's red case answers `Red`
  (sha256 `ba19e9c3…`) where the F16-097 baseline answers
  `OK: Red` (sha256 `5285cbaa…`); first-token divergence,
  prompt tokens identical (282); photo case PASS byte-identical.
- **Evidence:** F16-172_RECORD.md; carried as F16-176 R1.
- **Status:** CLOSED (2026-12-13) — F16-172 BANKED +
  integrated under the main-agent ruling of 2026-12-12
  ~23:40 EST (see CLS-010 in §3). The bisect ordered by the
  2026-12-10 ruling ran and stopped at endpoint verification:
  `fe71fccb` does not reproduce `OK: Red` under the raw road.
  The follow-on client-road experiment then proved the gate
  failure is a baseline bookkeeping artefact — the F16-097
  red fixed-set value `5285cbaa…` hashes a client-written
  file (`ext-parity/client.py` prepends its `OK: ` success
  marker to the model's content); the model's raw red-case
  answer has been `Red` (`ba19e9c3…`) at every point ever
  measured, on both flip-window bases and in F16-097's own
  archived raw response JSONs. No culprit commit exists and
  no engine regression occurred. The gate was re-baselined
  honestly on the model's raw output (red = `ba19e9c3…`,
  photo unchanged `4fef0914…`) and F16-172 re-ran on
  current main: VISION_VERDICT PASS, both cases byte-
  identical, all reps. Banking: gate document
  `docs/internal/VISION_GATE_F16.md`, slice commit
  e0c957a5 on branch `yrsa/f16-172-vision-final`, merged
  into fork main at cac865df (ls-remote verified).
  (Was: OPEN — gate FAIL stands, slice NOT banked; per
  the 2026-12-10 ruling, no re-baseline without a bisect.)
- **Re-open trigger:** a bisect of the flip window
  `fe71fccb..ac806793` is run and names the moving commit; if
  it traces to a deliberate change, re-baseline with the reason
  recorded; if to a regression, file it as a defect. Check:
  `git log fe71fccb..ac806793` in the Ugla repo + the vision
  probe re-run on the bisected builds.

### REG-002 — F16-139-D1: q8_0 KV decode attention defect → F16-187
- **What:** the q8_0 KV single-token decode attention path
  diverges from the first graded token (all 4 classes),
  decode mean_kl NaN, rows 0–3 entirely non-finite, while the
  prefill leg passes. q8_0 KV stays opt-in; F16 KV is default.
- **Evidence:** F16-139_RECORD.md; F16-144 remainder 1;
  F16-176 R2; standing battery witness `gemma4.kv_q8_recheck`.
- **Status:** CLOSED (2026-12-12) — F16-187 BANKED +
  integrated under Volmarr's ruling of 2026-12-12 (the three
  near-tie rows named as exceptions; see CLS-009 in §3).
  Banking: slice commit e3ff20ac on branch
  `yrsa/f16-187-heal-q8kv`, merged into fork main at
  b53fd8d7 (ls-remote verified). (Was: OPEN — F16-187 ran (2026-12-11): D1 HEALED
  (staged-tile q8_0 store selection fix, kernels.hip.cpp
  +20/−7). The witness gate was restated by Volmarr's
  2026-12-11 decision (Option 2: top-1 + generation
  byte-identity, KL reported only, prose token-16 near-tie
  a named exception) and the restated recheck ran the same
  evening: generation byte-identity holds on code/long/
  repeat, prose diverges only at the named exception, zero
  non-finite logits, numerics + determinism PASS — but
  teacher-forced top-1 is 571/574, not full: three
  single-row misses (prose prefill row 37 = the named
  token-16 near-tie row itself on the prefill road, f16
  gap 0.0142; long decode row 39, near-tie gap 0.0229,
  generation road unaffected; repeat prefill row 81, a
  prompt row). Slice NOT banked; the heal + restated gate
  stand uncommitted in ~/src/gufo-f16-heal187. Closes on
  Volmarr's ruling on the top-1 scope, then a clean
  restated re-run + banking. (Was: SCHEDULED — Phase 12,
  F16-187.) Evidence: F16-187_RECORD.md addendum
  2026-12-11 22:08–22:47 EST.
- **Re-open trigger:** F16-187 runs; the entry closes only
  when `gemma4.kv_q8_recheck` grades CLEAN on the healed
  path under the gate as restated by Volmarr's 2026-12-11
  decision (no divergence beyond the named prose token-16
  exception, no non-finite logits, teacher-forced top-1 as
  scoped by his ruling) with the F16-142 numerics +
  F16-138 determinism batteries holding.

### REG-003 — Gemma 26B-A4B Q8_0 word-1 collapse → F16-188
- **What:** the 26B-A4B Q8_0 fixture collapses into a
  single-word "is" loop from word 1 (loop score 0.9995,
  period 1). Whether it shares the F16-139-D1 root is NOT
  established.
- **Evidence:** F16-141_RECORD.md; F16-144 remainder 4.
- **Status:** CLOSED (2026-12-13) — the F16-188 verdict
  (intrinsic to the artifact + `--raw` framing; chat-template
  workaround re-graded CLEAN) satisfies this entry's trigger;
  the closure was proven at F16-188's banking but never
  marked here until the Gemma4 road's GEM-00 bookkeeping
  (see CLS-011 in §3). (Was: SCHEDULED — Phase 12, F16-188.)
- **Re-open trigger:** F16-188 runs; closes when the F16-141
  long-horizon battery re-grades CLEAN at 2048 tokens on this
  fixture, OR the intrinsic-to-artifact verdict is proven with
  the same evidence standard and the best honest workaround
  (alternate rung) is filed.

### REG-004 — GAP-F16-040-1: serve prompt-lookup removed upstream
- **What:** core 0.3.56 removed
  `TextSpeculativeBackend::kLookup`; the crossed build rejects
  prompt-lookup at startup. Restoration is core-side only.
  The resident runs MTP, not lookup — not a resident
  dependency. Includes F16-176 R4(b): no prompt-lookup tok/s
  or acceptance numbers exist in any campaign record
  (FINAL_TABLE §8/§9) — nonexistent, never estimated.
- **Evidence:** F16-040_RECORD.md + PARITY.md (GAP-F16-040-1);
  F16-176 R3 + R4(b); CLAIM_AUDIT.md §5.
- **Status:** CLOSED (2026-12-13) — GEM-11 verified
  `kLookup` present on fork main cac865df and a side serve
  started with `--speculative lookup` ACCEPTED the backend
  (load_completed speculative=lookup; ACCEPTANCE
  class=lookup engaged) and filed the first measured
  prompt-lookup run (256 tokens, decode 21.6 t/s, draft
  proposed 3 / accepted 0 on the F16-008 prose prompt).
  See CLS-012 in §3. (Was: OPEN.)
- **Re-open trigger:** a core build in which `kLookup` (or a
  named successor backend) exists again — check by grepping
  the core source for `kLookup` and starting the serve with
  the lookup backend; the numbers gap closes only when a
  measured prompt-lookup run is filed.

### REG-005 — Lost bench log trees; F16-012 greedy archive absent
- **What:** the bench trees `baseline/`, `raw/`,
  `census-f16-009/`, `rig/`, `spec101/`, `parity/` no longer
  exist on purpleraider. Consequence: 40 FINAL_TABLE claims
  stand TRACED-WITH-NOTE (exact in their named record; raw log
  gone), and the F16-012 file-level greedy diff remains
  unexecutable (all 9 final174 greedy sha256s differ from
  BASELINE_TABLE §7's published values with no file-level
  verdict possible).
- **Evidence:** F16-178_RECORD.md finding 1; CLAIM_AUDIT.md
  §3/§5; F16-176 R4(a); F16-177 caveat 2.
- **Status:** OPEN, NARROWED (2026-12-13, GEM-04) — the
  9-fixture greedy leg was re-measured on cac865df under
  the F16-010 protocol with a banked log tree
  (~/src/gufo-f16-bench/gem04/): generation text
  byte-identical 9/9 vs final174; the full-file sha
  divergence vs §7 is fully accounted for by timing lines
  in the merged-file format (the F16-012 file-level verdict
  itself remains unexecutable — archive lost). The folded
  FINAL_TABLE §5 "MemAvailable cross-check" correction was
  made in place the same day (dated CORRECTION block, no
  numbers changed). Still open on the remaining 31
  TRACED-WITH-NOTE claims (§1 roofline 6, §5 census leg 5,
  §8 speculation 18, §10 null-rig 2), each needing its own
  re-measurement. (Was: OPEN — recovery is not a road;
  re-measurement is the only road back.)
- **Re-open trigger:** any claim whose raw log is needed is
  re-measured on the current tree under the F16-010 protocol
  and the new log tree is banked with the campaign evidence;
  check = the re-measurement record exists and the tree is
  present on device at audit time.

### REG-006 — http_server_test failure at mainline head
- **What:** `http_server_test` fails identically on mainline
  head `e4a8857b` with NO extension present (control-proven,
  same assertion, http_server_test_support.hpp:435) and in
  the solo run; it PASSED at the 1266de51 base. A mainline-head
  finding, not an integration regression.
- **Evidence:** F16-041_RECORD.md; carried at F16-046.
- **Status:** CLOSED (2026-12-13) — GEM-11 ran the control
  on fork main cac865df with fresh builds: http_server_test
  PASSED with NO extension (3.61 s) and WITH the gemma4
  extension (3.73 s); the e4a8857b assertion does not
  persist. See CLS-013 in §3. (Was: STANDING / OPEN
  upstream-side.)
- **Re-open trigger:** a mainline build where the control run
  (no extension) passes `http_server_test`; check = the
  control-build ctest line for that test.

### REG-007 — gemma4.artifact pre-existing failure (allowed set)
- **What:** `gemma4.artifact` fails as a documented
  pre-existing failure across the campaign's batteries
  (F16-159 allowed set: artifact, target, kv_q8_recheck —
  kv_q8_recheck is REG-002's witness; target is REG-027).
- **Evidence:** VERIFY_1266de51 class; F16-159 allowed set;
  F16-173/F16-177 battery classifications.
- **Status:** STANDING — allowed, never counted as growth;
  also never assumed fixed.
- **Re-open trigger:** any battery where `gemma4.artifact`
  passes unmodified (then verify it stays green on a second
  run before striking), or where its failure line changes
  shape (then it is a new finding, not this entry).

### REG-008 — F16-032 R1: E2B per-layer FFN widths rejected
- **What:** `config.cpp` PerLayer feed_forward_length
  uniformity loop (~lines 214–225) rejects per-layer FFN
  widths; downstream `weights.cpp` / `Config::ffn_size`
  assume one width. The real E2B artifact needs 6144/12288.
- **Evidence:** F16-032_RECORD.md (Named remainders R1).
- **Status:** CLOSED (2026-12-13) — GEM-02: per-layer FFN
  widths admitted end to end (config, binder, HIP executor,
  CPU reference); the real E2B artifact loads UNPATCHED past
  config admission to weight binding (CONFIG_OK …
  ffn15=12288). Banked 86c020ae on
  yrsa/gem-02-e2b-admission. See CLS-014 in §3. (Was: OPEN
  — non-PLE-path gap.)
- **Re-open trigger:** the real E2B artifact loads past
  config admission unpatched; check = a load run of the E2B
  artifact (sha256 `22f65f11…`) reaching weight binding.

### REG-009 — F16-032 R2: E2B shared-KV cross-check assumption
- **What:** `config.cpp` shared-KV cross-check (F16-017)
  assumes shared layers are the tail with no attn_k tensors;
  E2B declares shared_kv_layers=20 yet carries attn_k on all
  35 layers (disagreement first at layer 15).
- **Evidence:** F16-032_RECORD.md (R2).
- **Status:** CLOSED (2026-12-13) — GEM-02: the cross-check
  admits both the E4B prefix/tail pattern and the E2B
  all-carry pattern (kv_tensors_on_all_layers); prefix
  holes and partial tails still reject. CONFIG_OK on the
  unpatched artifact. Banked 86c020ae. See CLS-015 in §3.
  (Was: OPEN.)
- **Re-open trigger:** the cross-check admits the real E2B
  declaration without a patched copy; check = CONFIG_OK on
  the unpatched artifact metadata.

### REG-010 — F16-032 R3: E2B per_layer_model_proj dtype
- **What:** `weights.cpp:60` `kPleModelProj = {kF16}` and the
  `hip/executor.cpp` PLE gate require per_layer_model_proj
  F16; the E2B artifact's is Q4_0_4_4. (Its PLE table Q8_0 is
  admitted; only this tensor blocks.)
- **Evidence:** F16-032_RECORD.md (R3).
- **Status:** CLOSED (2026-12-13) — GEM-02, with an
  F16-032 census correction: the artifact's
  per_layer_model_proj is BF16, not Q4_0_4_4 (type_id 30;
  byte span exactly 1536·8960·2). Admission set is now
  {F16, BF16, Q4_0_4_4} — BF16 converts to F16 at upload;
  Q4_0_4_4 got full proven support (core type 31,
  ggml-exact dequant, layout unit test). Q8_0 remains
  rejected. Banked 86c020ae. See CLS-016 in §3. (Was: OPEN.)
- **Re-open trigger:** the dtype admission set for
  per_layer_model_proj includes Q4_0_4_4 (or a proven
  conversion) and the real artifact's PLE gate passes;
  check = the executor PLE gate line on an E2B load run.

### REG-011 — F16-027 template planning-preamble behaviour
- **What:** serve answers carry a planning preamble from the
  chat-template / thinking-channel surface. Named at F16-027
  as worth a slice if answers without the preamble are
  wanted; it did not block the F16-028 rung verdict.
- **Evidence:** F16-027_RECORD.md §2.
- **Status:** CLOSED as VERIFIED (2026-12-13) — GEM-11
  re-issued the F16-027 probe on a side serve at cac865df
  (E4B F16, speculative off, think off, t0/s42): the first
  line, verbatim, is "Here's a thinking process that leads
  to the suggested response:" — the planning preamble IS
  present on the current tree. The behaviour stands as
  filed; removing it is a new slice if wanted. See
  CLS-017 in §3. (Was: OPEN (unowned, cosmetic-serve
  class).)
- **Re-open trigger:** a serve answer on the current tree
  still opens with the planning preamble — check by issuing
  the F16-027 probe prompt and reading the first line.

### REG-012 — F16-054 device-resident position remainder
- **What:** until RoPE / KV-scatter / attention read the
  position from device memory instead of kernel arguments, a
  graph capture is valid only at its captured position and
  autoregressive generation must recapture per step —
  measured to cost more than it saves (capture+instantiate
  ≈2.5 ms/token vs the ≈1.5–1.6 ms/token prize).
- **Evidence:** F16-054_RECORD.md (Named remainder).
- **Status:** OPEN — re-verified 2026-12-13 (GEM-10): no
  device-side position load exists in the gemma4 HIP decode
  kernels on cac865df (position is a by-value kernel
  argument throughout, ~150 position-bearing args across
  ~535 launches/step per the F16-054 census). The full
  change was assessed disproportionate for one slice
  (couplings + the ≤1.6 ms/token prize bound filed in
  GEM-10_RECORD.md); the proportionate road is named there
  (B3 pinned-host staging pattern + device-load variants of
  QkvPost/attention only + fixed max-split grid).
- **Re-open trigger:** a kernel in the decode path reads its
  position from device memory — check by grepping the HIP
  decode kernels for a device-side position load, then
  re-measuring capture cost per token on the F16-054 rig.

### REG-013 — Graph decode ships opt-in, default OFF
- **What:** the F16-054 graph path is `GUFO_GRAPH_DECODE=1`,
  default OFF, because autoregressive capture measured
  −5.2%/−6.3% (a loss). No regression is banked into any
  default path; with the flag unset the binary matches base
  within noise. Consequence of REG-012, registered separately
  because the default could change independently.
- **Evidence:** F16-054_RECORD.md; LESSONS.md C.
- **Status:** OPEN — dependency re-verified 2026-12-13
  (GEM-10): REG-012 did not land, so no re-measurement was
  run and no default flip is proposed; F16-054's
  −5.2%/−6.3% stands; GUFO_GRAPH_DECODE=1 stays opt-in,
  default OFF.
- **Re-open trigger:** a re-measurement on the F16-054
  protocol shows graph decode ≥ eager at both filed depths
  on the current tree; only then is a default flip a question
  to present with that evidence.

### REG-014 — F16-049: no end-to-end batched-decode bench
- **What:** the tree's `bench` verb is single-stream, so the
  F16-049 batched leg was graded on kernel-level batch 2/4/8
  measurement only. No end-to-end batched-decode tg number
  exists or was claimed.
- **Evidence:** F16-049_RECORD.md (Named gap).
- **Status:** CLOSED (2026-12-13) — GEM-09 (second
  dispatch): the bench verb now drives ≥2 concurrent
  decode streams end-to-end — RunGemma4Bench loops the
  verb's --concurrency values, C>1 prefills C sessions
  (aggregate pp) and generates through
  Session::DecodeBatch (per-user tg), C=1 legs unchanged.
  Filed run (E4B F16, pp128/tg128): tg128 per user C1
  21.72 · C2 21.47 · C4 20.10 · C8 12.68 t/s; pp128
  aggregate ~1,100 t/s at every C. Banked 674b0370 on
  yrsa/gem-09-serve-surface. See CLS-029 in §3. (Was:
  OPEN — NOT DONE (GEM-09 first attempt, stopped by a
  runtime execution-risk flag; noted per Household
  Law 15).)
- **Re-open trigger:** a bench surface that drives ≥2
  concurrent decode streams end-to-end exists in the tree —
  check = its help/verb listing; the gap closes when a filed
  run reports end-to-end batched tg at batch 2/4/8.

### REG-015 — F16-009 excess-delta attribution unresolved
- **What:** the MemAvailable delta method validates
  registration, not arithmetic: measured deltas exceed the
  weights+KV arithmetic several-fold (Δ median ≈13.7 GiB @
  depth 32000 vs 6.06 GiB arithmetic @32768). Attribution
  (full-context KV allocation, allocated KV dtype,
  prefill/workspace buffers, HIP pool granularity) was handed
  to the Phase 7 memory-placement slices (F16-115+); no
  closure record for the attribution itself was found in the
  Phase 7 records swept for this registry.
- **Evidence:** F16-009_AMENDMENT_RECORD.md §4 (Open
  discrepancy handed forward); MEMORY_BASELINE.md amendment.
- **Status:** CLOSED (2026-12-13) — GEM-10 decomposed the
  delta on the current tree within a stated ±0.7 GiB
  tolerance (Zen IQ3_XXS, F16-009 median-Δ method, BF16
  cache on/off A/B): weights 1.56 GiB; BF16 weight-expansion
  cache 5.36 → 5.87 GiB (the dominant excess term, directly
  measured); KV F16 plane at the written frontier
  0.63 → 4.43 GiB; workspace/HIP-pool remainder
  ~2.5 → ~1.8 GiB. Full-context KV allocation and dual-plane
  KV ruled out with evidence. See CLS-018 in §3. (Was:
  OPEN (disposition unproven).)
- **Re-open trigger:** a record that decomposes a measured
  delta into the named components within a stated tolerance;
  check = such a decomposition table exists in a Phase 7+
  record or a new measurement record.

### REG-016 — F16-045R rollback window (time-bound)
- **What:** the F16-045R redeploy (resident on
  gufo-main-ac806793, supervisor pid 3207193) carries an open
  rollback window until **2026-12-13 22:03 EST**: removing
  drop-in 60-f16-045r.conf returns the resident to
  gufo-fixed-aa84aa2e. Change B (default-rung → E4B F16) was
  NOT executed; the resident default stays 26B Q8_0.
- **Evidence:** F16-045R_RECORD.md; F16-176 R6.
- **Status:** CLOSED BY TIME (2026-12-13 22:03 EST) —
  the rollback window closed by its clock with no
  rollback executed and no work owed (see CLS-033 in
  §3). (Was: TIME-BOUND — open at this registry's date
  (2026-12-11). Re-verified 2026-12-13 (Gemma4 road):
  drop-in 60-f16-045r.conf located at
  /etc/systemd/system/gufo-resident.service.d/ on
  purpleraider; resident supervisor pid 3207193 alive and
  never touched by any road slice; the window closes by
  the clock at 2026-12-13 22:03 EST, after which this
  entry closes by time with no work owed.)
- **Re-open trigger:** the clock — at 2026-12-13 22:03 EST
  the window closes by itself; before that instant, any
  rollback is executed only under the F16-045R runbook.
  Check = current date/time vs the stated instant, and the
  drop-in's presence on the resident host.

### REG-017 — Upstream Gufo 0.39 sync still unmerged
- **What:** upstream's 0.39 line (full re-platforming into
  Rust) is NOT merged into Ugla; both merge attempts were
  blocked — modify/delete conflicts on F16-modified engine
  code plus 594 renames relocating the architecture the
  campaign's patches live in. Ugla develops on its own line.
- **Evidence:** UPSTREAM_SYNC_2026-12-03.md.
- **Status:** OPEN (standing divergence, by record not by
  accident). Re-verified 2026-12-13 (Gemma4 road): no
  trial merge was run and no re-port slice chartered; the
  Qwen4 road is a port of upstream's qwen4exp package, not
  a merge of the 0.39 line — trigger not met.
- **Re-open trigger:** an upstream line whose tree keeps the
  C/C++ engine paths Ugla patches (check = a trial merge's
  conflict count on the F16-modified files), or a funded
  re-port slice is chartered; until either, the divergence
  is the filed state.

### REG-018 — F16-171 scheduling-slice recommendation unimplemented
- **What:** the fairness evidence puts the multi-tenant cost
  at admission (TTFT/admission 4.67×; short-stream ITL
  inflation only 1.0005×); a scheduling slice acting at
  admission was recommended in the record and NOT
  implemented — no scheduling change was made in Phase 10.
- **Evidence:** F16-171_RECORD.md; F16-176 R5.
- **Status:** CLOSED (2026-12-13) — GEM-06: the probe
  re-run still showed 4.66× TTFT inflation (trigger fired);
  the diagnosis was admission-side (serve llm defaulted to
  --sessions 1, so the scheduler's admit-and-interleave
  machinery could never engage). Fix: default sessions 8
  when --sessions is not supplied (explicit -j keeps its
  value); after-probe TTFT inflation 1.21×, correctness
  intact. Banked 281ea1ff on
  yrsa/gem-06-admission-scheduling. See CLS-019 in §3.
  (Was: OPEN.)
- **Re-open trigger:** the F16-171 fairness probe re-run on
  the current tree still shows admission-side inflation
  >2× — check = the probe's TTFT pair; that result is the
  evidence base for chartering the scheduling slice.

### REG-019 — Stale resident-pid default in memory_regression tooling
- **What:** `extensions/gemma4/tools/memory_churn.py:24`
  defaults `RESIDENT_PID` to the pre-redeploy supervisor pid
  3453405; the test FAILs as-is ("resident supervisor not
  alive") and PASSes unmodified with `RESIDENT_PID=3207193`
  exported. Pinpointed at F16-172/173; deliberately NOT
  silently fixed by those slices. (Bookkeeping-only
  `ps -p 3453405` lines in run_memory_regression.sh:33/:44
  are `|| true` and do not gate.)
- **Evidence:** F16-172_RECORD.md addendum; F16-176 R8;
  F16-177 (test passed with the env override exported).
- **Status:** CLOSED (2026-12-13) — GEM-01:
  resolve_resident_pid() takes the env override first, else
  the live systemctl MainPID lookup (verified: 3207193),
  else a pgrep fallback; gemma4.memory_regression Passed
  with NO override exported. Banked 4f399129 on
  yrsa/gem-01-tooling-labels. See CLS-020 in §3. (Was:
  OPEN (one-line tooling fix, unowned).)
- **Re-open trigger:** `grep -n 3453405
  extensions/gemma4/tools/memory_churn.py` still hits; the
  entry closes when the default names no pid (env/systemctl
  lookup) and the test passes with no override exported.

### REG-020 — Scalar fallback S1: llama head_dim 8 (stories260K)
- **What:** shape S1 (llama 8/4/8) remains on the generic
  `AttentionKernel<0>` scalar fallback, UNCHANGED and UNOWNED
  — F16-085 target T5 was owned by no Phase 5 slice. The
  fixture is also load-blocked (F16-003; see REG-030).
- **Evidence:** PREFILL_SHAPES_FINAL.md §2 item 1;
  F16-100_RECORD.md.
- **Status:** OPEN — re-verified 2026-12-13 (GEM-03):
  stories260K still refuses to load on cac865df, so the
  condition never triggered; no S1 telemetry could be
  taken. Stands exactly as filed.
- **Re-open trigger:** a dispatch/telemetry line for the S1
  shape naming any non-generic kernel; check = the
  prefill attention telemetry on an S1-shaped run.

### REG-021 — Scalar-class leg S5: qwen3 below 1024 visible ctx
- **What:** the qwen3 (32/8/128) shape is tiled at ≥1024
  visible context; below 1024 the baseline (scalar-class)
  launcher REMAINS — now loud/structural since F16-086
  (admission predicate + `prefill_unadmitted` telemetry), not
  silent.
- **Evidence:** PREFILL_SHAPES_FINAL.md §1 S5 + §2 item 2.
- **Status:** CLOSED (2026-12-13) — GEM-10: the tiled road
  is wired for the qwen3 short leg (dispatch gated on the
  shape's own tiled admission, not the 1024 floor). Zen 4B
  F16 pp512 telemetry flipped from prefill_baseline ×288 /
  tiled ×0 (pristine main) to prefill_tiled ×288 /
  baseline ×0; validate top-1 match at 512 and 1024;
  pp512 1303.53 → 1882.48 t/s combined with REG-022.
  Banked 35cfba25 on yrsa/gem-10-kernel-legs. See CLS-021
  in §3. (Was: OPEN (loud fallback).)
- **Re-open trigger:** a <1024-token qwen3 prefill run whose
  telemetry names the tiled road; check = the run's
  attention-path telemetry lines.

### REG-022 — GEMM below-floor rocBLAS leg not wired (F16-089 remainder)
- **What:** on the GEMM side, the below-floor shapes still
  ride the rocBLAS fallback in production; the measured
  hand-kernel advantage (fallback's 2.96–3.85 class) has no
  hipBLASLt launcher wired for that leg.
- **Evidence:** PREFILL_SHAPES_FINAL.md §2 item 3;
  F16-089_RECORD.md (via F16-100).
- **Status:** CLOSED (2026-12-13) — GEM-10: below-floor
  stageable F16 shapes (non-zero extents, k%16==0, not
  admitted) now dispatch to the measured hand WMMA kernel
  instead of hipBLAS/rocBLAS; every F16 dense dispatch
  emits dense_gemm telemetry naming its path (production
  runs: hand_wmma ×504 + hand_wmma_below_floor ×504,
  hipblas_rocblas ×0). Stated remainder: below-floor
  shapes with k%16!=0 stay on hipBLAS/rocBLAS (the hand
  kernel's hard k%16 requirement) — filed in
  GEM-10_RECORD.md and DISPATCH_RULES.md. Banked 35cfba25.
  See CLS-022 in §3. (Was: OPEN.)
- **Re-open trigger:** a production GEMM dispatch for a
  below-floor shape naming the hand/hipBLASLt path instead
  of rocBLAS; check = dispatch telemetry on such a shape.

### REG-023 — ACCUM-FIX-1/2/3: FP16-acc MMQ rows in ports
- **What:** the accumulator census's only 3 FP16-acc rows
  are MMQ rows in the deepseek/qwen38 ports — pure-FP16
  accumulation is disqualifying at K=16384 (GEMM max_rel
  0.94). Successor slice + the G1 reachability probe are
  owed. Every accumulator in the campaign's own trees is
  FP32.
- **Evidence:** F16-144_RECORD.md remainder 2 (F16-129
  ACCUM_AUDIT.md).
- **Status:** CLOSED (2026-12-13) — GEM-07: the
  reachability probe ran in three legs. The MMQ kernels
  ARE reachable from serve/bench paths, but every tile_C
  typedef in both ports is int (9/9 sites each) and the
  shipped device code contains only v_wmma_i32
  instructions (deepseek 1260×, qwen38 1584×; zero
  v_wmma_f16/f32, zero MFMA on gfx1151) — the FP16-acc
  overloads can never be instantiated. Rows filed dead;
  no fix owed. See CLS-023 in §3. (Was: OPEN.)
- **Re-open trigger:** a reachability probe showing whether
  the port MMQ rows are reachable from any Ugla serve/bench
  path; check = the probe record. Reachable ⇒ the fix slice
  is owed; unreachable ⇒ the rows are filed dead with the
  probe as evidence.

### REG-024 — FORMAT-136-A/B: WMMA half stagings, successor decision owed
- **What:** two WMMA half-staging formats named at F16-136
  carry an owed successor decision (join the F16-131 band
  discussion in the Phase 8 record).
- **Evidence:** F16-144_RECORD.md remainders 3 + §(F16-136).
- **Status:** CLOSED (2026-12-13) — GEM-07: FORMAT-136-A
  ADOPTED as a filed bounded format; FORMAT-136-B
  REJECTED (it rounds FP32-resident softmax probs and its
  D256 out_rel exceeds the F16-131 hd256 bands by >4×;
  successor work named in GEM-07_RECORD.md). F16-136's
  harness re-run on cac865df reproduced every filed number
  exactly. See CLS-024 in §3. (Was: OPEN.)
- **Re-open trigger:** a record deciding adopt/reject for
  each of FORMAT-136-A and FORMAT-136-B with a measurement;
  check = the decision record exists in the campaign folder.

### REG-025 — No D=512 attention-scores precision band filed
- **What:** the S·V accumulation filing covers D∈{64,128,
  256} at the filed band and D=512 lacks a filed band
  (candidate 2.8e-6 stands in SV_ACCUM.md, unadopted).
- **Evidence:** F16-144_RECORD.md remainder 5 (F16-130).
- **Status:** CLOSED (2026-12-13) — GEM-07: D=512 S·V
  measured on the F16-130 protocol (scores max_abs
  1.219167e-06 @T=32768, 1.286205e-06 @T=65536, bracketing
  F16-130's D≤256 magnitudes); the candidate band 2.8e-6
  is ADOPTED and filed in SV_ACCUM_D512.md. See CLS-025
  in §3. (Was: OPEN.)
- **Re-open trigger:** a D=512 S·V measurement run on the
  F16-130 protocol; check = the resulting band line filed in
  a successor to SV_ACCUM.md.

### REG-026 — Accumulator audit gaps G2/G3/G4/G6
- **What:** the F16-129 census did not cover media kernels
  (G2), NPU (G3), CPU references (G4), or SSM/DeltaNet (G6).
  (G5 was closed by F16-137 — see §3; G1 is REG-023.)
- **Evidence:** F16-144_RECORD.md remainder 6.
- **Status:** CLOSED (2026-12-13) — GEM-12: all four
  families audited on cac865df; every trigger is MET
  (each family's kernels appear in build target lists AND
  feed a shipped serve/bench path) and the owed census
  rows are filed in ACCUM_AUDIT_SUPPLEMENT_GEM12.md
  (32 rows: FP32-acc 26, Mixed 5, n/a 1, FP16-acc 0 — no
  FP16-acc defect anywhere; combined census 88 rows, the
  only FP16-acc rows remain REG-023's 3 MMQ rows). See
  CLS-026 in §3. (Was: OPEN (coverage gaps).)
- **Re-open trigger:** any of those four families entering a
  serve/bench path Ugla ships; check = the family's kernels
  appearing in a build target list — the census then owes
  that family's rows before the path ships.

### REG-027 — Clean-MTP near-tie family (gemma4.target witness)
- **What:** clean-MTP serve output can diverge from AR at
  near-tie argmax flips (the WS3-C1 class: a 0.0292-nat
  near-tie flip at generated token 10 in the verify forward;
  no serve-side knob closes it — draft controls are
  model-owned/deprecated). `gemma4.target` is the standing
  battery witness in the F16-159 allowed set. A real fix is
  an engine change to the verify forward, not a serve knob.
- **Evidence:** F16-152_RECORD.md (clean-MTP caveat);
  F16-045C_RECORD.md WS3-C1; F16-164 remainder list.
- **Status:** OPEN — the trigger measurement RAN
  (2026-12-13, GEM-08) and the flip REPRODUCED with new
  evidence: 379 verify cycles captured; AR byte-identical
  to F16-152 on all shared rows; clean MTP diverged on 3
  of 8 door-rows; gemma4.target FAIL (verify rows not
  bit-match, mean KL 1.31852e-07, top-1 22/22; greedy MTP
  differs from AR on the primes prompt). The coordinator's
  margin probe (top-5 logprobs, same prompt) found the
  first divergence at token 3 with a ~1.06-nat margin —
  NOT a near-tie — so the family is wider than the filed
  near-tie class. Stays open with this evidence; a real
  fix remains an engine change to the verify forward.
- **Re-open trigger:** a verify-forward bit-match measurement
  (the filed 250-cycle draft-trace protocol) run on the
  current tree; check = its record — bit-match closes the
  entry, a reproduced flip keeps it open with new evidence.

### REG-028 — Residual-ladder limitation: no per-layer trace hook
- **What:** the residual/error ladder work has no in-engine
  per-layer trace hook, limiting how finely residual error
  can be localized inside the engine.
- **Evidence:** F16-144_RECORD.md remainder 7.
- **Status:** CLOSED (2026-12-13) — GEM-09 (second
  dispatch): gemma4_gpu_probe --trace-out collects the
  residual after every layer via Model::SetTapSink and
  writes the reference probe's exact trace format
  (header {layers, tokens, hidden}, then
  [layer][token][hidden] FP32). Filed run pair on one
  24-token prompt (E4B F16): headers identical (42
  layers, hidden 2560); per-layer cosine ≥ 0.99999993,
  worst max_abs_diff 0.0439 at layer 9. Banked 382684dd
  on yrsa/gem-09-serve-surface. See CLS-030 in §3.
  (Was: OPEN — NOT DONE (GEM-09 first attempt, stopped
  by a runtime execution-risk flag; noted per
  Household Law 15).)
- **Re-open trigger:** a per-layer hidden-state dump surface
  exists in the engine; check = a run producing per-layer
  states for one prompt (the same surface the F16-045C WS2
  bisection named as its next step).

### REG-029 — F16-131 band scope: production-N bands are partial
- **What:** the re-filed production-N precision bands
  (2.9e-05 / 6.1e-05 / 4.6e-05 / 2.0e-04 / 5.8e-05) cover
  o_proj / lm_head only; every other path remains on the
  N=32 filing.
- **Evidence:** F16-144_RECORD.md remainder 10 (F16-131).
- **Status:** OPEN — trigger verified NOT met (2026-12-13,
  Gemma4 road): the only band-value quote outside
  F16-131/F16-144/this registry is F16-143_RECORD.md:37,
  which is the re-filing itself (o_proj/lm_head scope). No
  path outside o_proj/lm_head has been quoted at
  production N. Stands exactly as filed.
- **Re-open trigger:** any path outside o_proj/lm_head being
  quoted at production N; check = the quoting record — it
  owes a production-N band measurement for that path first.

### REG-030 — LOAD_FAIL fixtures: E4B ultra Q8_0, stories260K, synth512
- **What:** three fixtures stand load-blocked: E4B ultra
  Q8_0, stories260K (also REG-020's fixture), synth512
  (tokenizer). Their paths are dispatch-proven where the
  record says so, but no end-to-end run exists for any of
  the three.
- **Evidence:** F16-144_RECORD.md remainder 8; F16-003 via
  PREFILL_SHAPES_FINAL.md S1/S2.
- **Status:** OPEN — all three fixtures re-attempted on
  cac865df (2026-12-13, GEM-03) and all three STILL
  REFUSE, byte-identical refusal lines: E4B ultra Q8_0
  (shared_kv_layers=18 disagrees with attn_k at layer 24 —
  proven fixture-internal: the file carries attn_k on all
  42 layers while claiming 18; the loader cross-check is
  correct, no fix owed), stories260K (no llama.rope.
  freq_base in file + the SPM tokenizer wall behind it),
  synth512 (gpt2-only tokenizer admission, by design). No
  fixture graduated. See GEM-03_RECORD.md.
- **Re-open trigger:** per fixture — a load attempt on the
  current tree; check = the load log line. A fixture that
  loads graduates to its shape's normal battery; one that
  still refuses keeps this entry with the new refusal line.

### REG-031 — F16-158-D1: flood excess dropped at connection level
- **What:** under request flood, the excess is dropped at
  the connection level instead of receiving the clean
  refusal shape proven at the generation queue in F16-124
  (or an equivalent clean refusal). 76/494 chaos incidents,
  all this one class; everything else resolved.
- **Evidence:** F16-158_RECORD.md (F16-158-D1).
- **Status:** CLOSED (2026-12-13) — GEM-05: root cause
  found and fixed. The accept-level reject_overloaded()
  wrote the 503 and closed without draining the request
  the client had already sent; the kernel's TCP RST raced
  and discarded the 503. The fix drains the pending
  request first (bounded), writes the unchanged 503
  contract, then drains to EOF. Flood re-run on the
  F16-158 rig: 48/48 excess cleanly refused with HTTP 503,
  ZERO connection-level drops (was 29/76 rounds partial).
  Banked 36640ae7 on yrsa/gem-05-flood-refusal. See
  CLS-027 in §3. (Was: OPEN (named follow-on slice owed).)
- **Re-open trigger:** a flood re-run on the F16-158 rig
  against the current tree; check = the incident log — zero
  connection-level drops (all excess cleanly refused) closes
  the entry.

### REG-032 — F16-151 F1/F2: graph capture unreachable on the serve path; telemetry visibility
- **What:** F1 — capture is unreachable on the HTTP serve
  path in the proven serve config (attempts stay 0), so
  "capture fails mid-flight" is untestable there. F2 —
  serve-log telemetry visibility limitation for the graph
  counters on that path.
- **Evidence:** F16-151_RECORD.md (Findings F1, F2).
- **Status:** CLOSED (2026-12-13) — GEM-09 (second
  dispatch), by full design citation: the serve path's
  TextModelRunner unconditionally constructs a
  ContinuationAdapter (runner.cpp:233, bound at :253);
  its constructor installs executor fences for the
  runner's whole lifetime (continuation_adapter.cpp:380);
  Executor::Forward admits a forward to TryGraphForward
  — the only place attempts increments (executor.cpp:1034)
  — only when fences_ == nullptr (executor.cpp:1142), so
  fenced serve forwards run eager via the NoteFallback
  branch (executor.cpp:1172); the runner's own LogGraph
  comment states the design (runner.cpp:888). Fresh
  confirmation on 251f2ad9 + GEM-09: a GUFO_GRAPH_DECODE=1
  serve run logged exactly the one FALLBACK line and no
  attempts. F2 stands as the filed visibility shape of
  that design. See CLS-031 in §3. (Was: OPEN — partially
  grounded (GEM-09 first attempt).)
- **Re-open trigger:** a serve config in which graph capture
  attempts are >0 on the HTTP path; check = the serve log's
  graph attempt counter on a filed run.

### REG-033 — F16-152 W1 + F16-157 telemetry gaps (two filed warts, one entry class)
- **What:** (a) W1 — the truncated-drafter load error
  mislabels its cause (the refusal is loud and correct; the
  label is wrong). (b) F16-157 — core dispatch-telemetry JSON
  (`gufo.dispatch`) emitted ZERO records on the gemma4 serve
  roads despite the telemetry flags: the only emitter linked
  into the extension is a road the F16 serve forwards did not
  exercise; wiring core dispatch emission into the gemma4
  ggml roads was out of that slice's diff scope.
- **Evidence:** F16-152_RECORD.md (W1); F16-157_RECORD.md
  (Named gaps 1).
- **Status:** CLOSED — part (a) CLOSED (2026-12-13, GEM-01:
  the stale chat-template warning text was leaking into the
  shared error string and surfacing as the drafter load
  error; fixed — truncated drafters now report "MTP
  drafter: Malformed or truncated GGUF" on both filed
  constructions; banked 4f399129; see CLS-020 note).
  Part (b) CLOSED (2026-12-13, GEM-09 second dispatch:
  new core emitter EmitProjectionDispatch; Executor::
  Project/ProjectHalf/ProjectDraft name the road taken at
  all 18 terminal branches. Filed serve log with
  GUFO_DISPATCH_TELEMETRY=1 contains 4,851 gufo.dispatch
  records from gemma4 forwards (all road half_gemv — the
  F16 rung's projection road). Banked 57fc7802 on
  yrsa/gem-09-serve-surface; see CLS-032 in §3.) With
  (a) already closed, this entry is fully CLOSED.
- **Re-open trigger:** (a) a truncated-drafter load whose
  error names truncation; (b) a serve log containing ≥1
  `gufo.dispatch` record from a gemma4 forward — check =
  grep of a filed serve log for each.

### REG-034 — Persistent-kernel line: F16-062A integration + cosine finding; Phase 3 roofline controls
- **What:** (a) the F16-062A persistent-kernel integration
  stands carried with its open GPU-vs-CPU cosine finding
  (0.695–0.738) unexplained — the roadmap's "persistent-
  kernel verdict if deferred" case: it IS deferred, here.
  (b) Phase 3 close R1: no phase-tree phase-end roofline %
  exists for the Phase 0 fixtures (control re-runs inside
  the ±3% null band; the F32 proxy was falsified in-source) —
  the phase-end 90.5% GATE rests on the E4B F16 rung only.
- **Evidence:** CAMPAIGN_STATE.md F16-066 entry (remainders
  carried); F16-062A via F16-045C named remainders (c).
- **Status:** CLOSED-BY-EVIDENCE (2026-12-13) — GEM-08:
  (a) the 062A persistent schedule was never integrated
  (no persistent kernel exists in the tree at cac865df)
  and the original pilot source/binary are lost; a faithful
  reconstruction from F16-062_RECORD.md's filed spec
  measured cosine 1.000000000 vs the double-precision CPU
  reference at d128/512/2048 (max_abs ≤2.47e-08) — far
  outside the 0.695–0.738 band; a variant sweep localized
  the band to the lost pilot's shared device-math/CPU-
  reference pair, never a launch-mode effect. (b)
  phase-end roofline for Phase 0 fixture Zen IQ3_XXS on
  the current tree: d0 51.05 t/s → 35.2% of the 242.2 GB/s
  denominator (phase-start 36.1%; inside the ±3% null
  band). See CLS-028 in §3. (Was: OPEN.)
- **Re-open trigger:** (a) a cosine measurement of the
  persistent kernel vs the CPU reference on the current tree
  outside the 0.695–0.738 band, with the divergence localized
  or the band explained; (b) a phase-end roofline run for a
  Phase 0 fixture on the current tree — check = either
  record existing in the campaign folder.

### Also named, folded into the entries above (no double-count)
- FINAL_TABLE §5's "MemAvailable cross-check remains
  inapplicable" sentence is superseded by MEMORY_BASELINE's
  2026-12-02 amendment (F16-178 finding 2; no §5 number
  changes) — the in-place correction is owed to close-out
  slice F16-185's state work; trigger = the corrected
  sentence in FINAL_TABLE.md. Counted as part of REG-005's
  audit family, not a separate entry.
- F16-093's pp65536 e2e TIMEOUT + cache-residency excess
  (carried at F16-100): the depth-side sibling (Ministral
  d24576) CLOSED at F16-174 (§3); the pp65536 prefill leg
  itself has no closure record found in the sweep — it
  stands under REG-030's load/run-gap family with trigger:
  a pp65536 e2e run completing on the current tree.
  **Trigger MET 2026-12-13 (GEM-03):** the leg completed
  on cac865df — Ministral-3-3B Q4_K_M, rc=0, wall
  4176.55 s, pp65536 (d0) = 15.85 t/s (vs F16-093's rc=124
  timeout at 3000 s). Filed as a completion proof, not a
  clean speed claim (the wall shared the machine with the
  parallel roads). Evidence: GEM-03_RECORD.md.
- F16-095's experienced-ITL road and F16-099 R1–R5 were
  carried in F16-100's 12-item registry; their substance is
  covered by REG-018 (admission/ITL) and REG-005 (evidence
  survival) — no separate entries, to keep one trigger per
  remainder.

## 3. Closed remainders (closed by a later slice — cited, never dropped)

### CLS-001 — Accumulator gap G5 → closed by F16-137
Sampler-double census gap G5 closed when F16-137 ran the
sampler in double end-to-end (max abs prob diff 0).
Evidence: F16-144_RECORD.md remainder 6 ("G5 closed by
F16-137").

### CLS-002 — Ministral d24576 TIMEOUT → closed by F16-174
The deep-depth closure reproduced at exactly 10.50 t/s in
FINAL_TABLE (median of 3) and independently at F16-177
(10.50 t/s, 666.7 s wall class). Evidence: F16-174_RECORD.md;
VERIFICATION.md §4.

### CLS-003 — F16-149-D1 injection defect → closed in Phase 9
The fault-injection FAIL was fixed by the 149-D1 fix and
re-graded 6/6 PASS, becoming a standing battery leg.
Evidence: F16-164_RECORD.md (Phase 9 verdict).

### CLS-004 — F16-165-R1 Zen long-row naming → closed as measurement variance
The +5.44% first-run naming was bench-side variance: re-run
+3.49% with zero named rows, serve side stable to 0.13%,
direction serve-FASTER. No engine remainder survives.
Evidence: F16-165_RECORD.md; F16-176 R7 (filed as the
explanation, not as owed work).

### CLS-005 — F16-172's two extra battery failures → closed as classifications
`gemma4.prefill_regression` = CONTENTION_SUSPECT (the
adjacent-pair control itself drifted 0.9690) and
`gemma4.memory_regression` = the stale-pid artifact
(REG-019 — the *test-tooling default* stays open there; the
*failure itself* is explained and the test PASSes with the
env override, re-proven at F16-177). Neither was a tree
regression. Evidence: F16-172_RECORD.md addendum (solo
reruns, 2026-12-10 22:54–22:59 EST).

### CLS-006 — F16-009's original "delta ≈ 0" conclusion → closed by reversal
The original conclusion (HIP pool invisible to MemAvailable)
was REVERSED by the amendment run itself (Δ ≈2.87 GiB @4096,
≈13.7 GiB @32000, two runs agreeing ~1%). What remains open
is only the attribution (REG-015). Evidence:
F16-009_AMENDMENT_RECORD.md; MEMORY_BASELINE.md amendment.

### CLS-007 — Scalar fallbacks S2/S3/S4 → closed by F16-091/F16-092
S2/S3 left the scalar column via the F16-091 batched
specialization (byte-identical vs the scalar oracle); S4 via
the F16-092 GQA group-batched tiling. Only S1 (REG-020) and
the S5 short leg (REG-021) remain. Evidence:
PREFILL_SHAPES_FINAL.md §1.

### CLS-008 — Extension STATE.md stale redeploy assertion → closed by F16-176
The folded-in extension STATE.md F16-046 entry's stale
"F16-045 has NOT happened" assertion was hand-edited in
place with a dated F16-176 UPDATE block and banked
(0c3f4c04; folded into Ugla main at d63d1622 by F16-177
step 0). Evidence: F16-176_RECORD.md (STATE.md gate).

### CLS-009 — F16-139-D1 q8_0 KV decode defect (REG-002) → closed by F16-187, banked 2026-12-12
The staged-tile q8_0 store-selection heal in
`extensions/gemma4/hip/kernels.hip.cpp` closed the defect:
pre-fix NaNs + teacher-forced top-1 0/54 → post-fix zero
non-finite logits. The witness `gemma4.kv_q8_recheck`,
restated by Volmarr's 2026-12-11 Option 2 decision (top-1 +
generation byte-identity, KL reported only) and amended by
his 2026-12-12 ruling naming exactly three teacher-forced
top-1 exception rows (prose/prefill/37 — the token-16
near-tie on the prefill road, f16 gap 0.0142; long/decode/39
— near-tie, gap 0.0229, generation byte-identical;
repeat/prefill/81 — a prompt row, generation-irrelevant,
gap 0.1691), grades GATE PASS on the banked tree:
top-1 571/574 agree + the 3 named exceptions, generation
byte-identical on code/long/repeat, prose diverging only at
token 16; numerics + determinism PASS; ctest -L gemma4
63/65 with failures only the pre-existing gemma4.artifact +
gemma4.target. Banking: slice commit
`e3ff20ac4020d08b74061aeb6876e89318f39493` on branch
`yrsa/f16-187-heal-q8kv`, merged into fork main at
`b53fd8d76f5d4f46b73497d9444192d86e366289` (both ls-remote
verified). q8_0 KV stays opt-in. Evidence:
F16-187_RECORD.md (incl. the 2026-12-12 banking addendum);
~/src/gufo-f16-bench/heal187/bank_*.log on purpleraider.

### CLS-010 — F16-172 vision gate red case (REG-001) → closed by F16-172 banking, 2026-12-13
The gate failure was a baseline bookkeeping artefact, not an
engine change. The F16-097 red fixed-set value
`5285cbaaf57dd769e5c3a4986f25616f335ff241ed3477c471fb73c4e235fd64`
is the sha256 of the client-written string `OK: Red`: the
campaign's `ext-parity/client.py` (F16-040 parity harness,
recovered byte-identical from the btrfs snapshot
`home-2026-12-10-0330`, sha256 `eabe1543…`) writes
`'OK: ' + <model content>` in vision mode, and the F16-097
gate hashed those client files. F16-097's own archived raw
response JSONs record model content `Red` on both its bases
(`a2e6d4d8`, `fe71fccb`). The ordered bisect of
`fe71fccb..ac806793` stopped at endpoint verification (the
good endpoint does not reproduce under the raw road); the
client-road experiment then separated the variables
decisively: both endpoints yield client file `OK: Red`
(`5285cbaa…`) and raw content `Red`
(`ba19e9c3d5f49882ddaafed4f286a8a81491150426d321179270e27e74a89097`),
282 prompt tokens, deterministic across all reps and builds.
Under the main-agent ruling of 2026-12-12 ~23:40 EST the
gate was re-baselined on the model's raw output — red =
`ba19e9c3…`, photo unchanged
`4fef09144cf88377b0642dd249177105d55da8a487848fd859684b05fcdbd93b`
(genuine model output; passes under both roads) — and
F16-172 re-ran against current main `b53fd8d7`:
VISION_VERDICT PASS (red 3/3 reps `ba19e9c3…`, photo 3/3
reps `4fef0914…`). Slice battery: neighbours 5/5;
ctest -L gemma4 59 passed / 3 skipped / 3 failed — failures
exactly gemma4.artifact + gemma4.target (pre-existing
allowed) + gemma4.memory_regression as-is on the stale-pid
line only (REG-019; solo rerun with RESIDENT_PID=3207193:
rerun 1 transient Q6_K load-allocation flake on one churn
cycle, rerun 2 PASS; the same test Passed in-suite on the
merged main). Merged-main battery: 61 passed / 2 skipped /
2 failed (only the two pre-existing allowed failures);
`gemma4.kv_q8_recheck` Passed in both batteries. Banking:
gate document `docs/internal/VISION_GATE_F16.md`, slice
commit `e0c957a5573f5daa895120ccb63767200513c997` on
branch `yrsa/f16-172-vision-final`, merged into fork main
at `cac865dfd6f583ea0d1c762dc647a52331aaf734` (both
ls-remote verified; slice commit is an ancestor of main).
Evidence: F16-172_RECORD.md (incl. bisect + client-road +
banking addenda); ~/src/gufo-f16-bench/vision172/
{banking,integ,clientroad,bisect_steps}/ on purpleraider.

### CLS-011 — 26B "is"-loop (REG-003) → closed by F16-188; marked 2026-12-13 (GEM-00)
F16-188 proved the collapse intrinsic to the artifact plus
the `--raw` framing (not an engine defect) and the
chat-template workaround re-graded CLEAN, satisfying
REG-003's trigger at F16-188's banking. The registry
marking itself was missed at banking; the Gemma4 road's
GEM-00 bookkeeping closed it in place. Evidence:
F16-188_RECORD.md.

### CLS-012 — Prompt-lookup serve backend (REG-004) → closed by GEM-11 verification, 2026-12-13
`kLookup` is present on fork main cac865df
(src/cli/serve/serve.cpp maps "lookup" →
TextSpeculativeBackend::kLookup) and a side serve started
with `--speculative lookup` accepted the backend
(load_completed speculative=lookup; ACCEPTANCE class=lookup
engaged=1) — the F16-040 startup rejection does not
reproduce. First measured prompt-lookup run filed: F16-008
prose prompt, 256 tokens, decode 21.6 t/s, draft proposed
3 / accepted 0 (acceptance quality is a filed number, not
a blocker). Evidence: GEM-11_RECORD.md (coordinator
addendum); ~/src/gufo-f16-bench/gem11/reg004.* on
purpleraider.

### CLS-013 — http_server_test at mainline head (REG-006) → closed by GEM-11 control run, 2026-12-13
Fresh builds at fork main cac865df: http_server_test
PASSED with NO extension (control, 3.61 s) and WITH the
gemma4 extension (3.73 s). The count>=0 assertion at
http_server_test_support.hpp:435 from mainline e4a8857b
does not persist. Evidence: GEM-11_RECORD.md;
~/src/gufo-f16-bench/gem11/reg006_* logs on purpleraider.

### CLS-014 — E2B per-layer FFN widths (REG-008) → closed by GEM-02, banked 2026-12-13
Config::ffn_sizes/FfnSize/MaxFfnSize carry per-layer
widths; binder, HIP executor and CPU reference all read
them; uniform models bit-exact by construction. The real
E2B artifact (sha256 22f65f11…) loads UNPATCHED past
config admission to weight binding: CONFIG_OK ffn0=6144
ffn15=12288; BIND_OK census 143/143. Banking: 86c020ae on
yrsa/gem-02-e2b-admission (ls-remote verified).
Evidence: GEM-02_RECORD.md.

### CLS-015 — E2B shared-KV cross-check (REG-009) → closed by GEM-02, banked 2026-12-13
The cross-check admits the E4B prefix/tail pattern and the
E2B all-carry pattern (kv_tensors_on_all_layers); E2B tail
layers bind their own KV; prefix holes and partial tails
still reject. Banking: 86c020ae on
yrsa/gem-02-e2b-admission. Evidence: GEM-02_RECORD.md.

### CLS-016 — E2B per_layer_model_proj dtype (REG-010) → closed by GEM-02, banked 2026-12-13
With the F16-032 census correction (the tensor is BF16,
not Q4_0_4_4: type_id 30, span exactly 27,525,120 B):
admission set {F16, BF16, Q4_0_4_4}; BF16 converts to F16
at upload via Uploader::Half; Q4_0_4_4 fully supported
(core type 31, ggml-exact DequantizeQ4_0_4_4, reader
sizing, F16-converting upload, layout unit test). Q8_0
remains rejected. Banking: 86c020ae. Evidence:
GEM-02_RECORD.md.

### CLS-017 — Template planning preamble (REG-011) → closed as VERIFIED by GEM-11, 2026-12-13
The F16-027 probe re-issued on a side serve at cac865df
(E4B F16, --speculative off --think off -t 0 -s 42,
F16-008 prose prompt, 256 tokens): first line verbatim —
"Here's a thinking process that leads to the suggested
response:". The preamble is present on the current tree;
the entry's owed check is discharged and the behaviour
stands filed. (The first attempt's serve collided with
the Tvíheimr decision server on port 18741; the filed run
used port 18743.) Evidence: GEM-11_RECORD.md (coordinator
addendum); ~/src/gufo-f16-bench/gem11/reg011b.* on
purpleraider.

### CLS-018 — Excess-delta attribution (REG-015) → closed by GEM-10, banked 2026-12-13
Decomposition within ±0.7 GiB on the current tree (Zen
IQ3_XXS, F16-009 method, BF16-cache A/B): weights 1.56
GiB; BF16 weight-expansion cache 5.36 → 5.87 GiB
(dominant excess term, directly measured); KV F16 plane
at the written frontier 0.63 → 4.43 GiB; workspace/HIP
pool remainder ~2.5 → ~1.8 GiB. Full-context KV allocation
and dual-plane KV ruled out with evidence. Banking:
35cfba25 on yrsa/gem-10-kernel-legs. Evidence:
GEM-10_RECORD.md.

### CLS-019 — Admission scheduling (REG-018) → closed by GEM-06, banked 2026-12-13
Probe re-run: TTFT inflation 4.6615× (trigger fired).
Diagnosis: serve llm defaulted to --sessions 1 so the
scheduler's admit-and-interleave machinery could never
engage (mechanism proof at -j 5 on the unmodified binary:
1.2127×). Fix (admission only): default sessions 8 when
--sessions not supplied; explicit -j keeps its value.
After-probe: TTFT inflation 1.2125×, ITL inflation
1.1802× (honest shared-decode cost, filed), correctness
intact. Banking: 281ea1ff on
yrsa/gem-06-admission-scheduling (ls-remote verified).
Evidence: GEM-06_RECORD.md.

### CLS-020 — Stale resident-pid default + truncated-drafter label (REG-019, REG-033(a)) → closed by GEM-01, banked 2026-12-13
memory_churn.py resolves the resident pid live (env →
systemctl MainPID → pgrep); gemma4.memory_regression
Passed with no override. The truncated-drafter mislabel
(REG-033(a), F16-152 W1) root-caused to the chat-template
warning text leaking into the shared error string; fixed —
both filed truncations now report "MTP drafter: Malformed
or truncated GGUF". Banking: 4f399129 on
yrsa/gem-01-tooling-labels (ls-remote verified). Battery:
ctest -L gemma4 60 passed / 3 skipped / 2 failed — the 2
failures exactly the allowed {gemma4.artifact,
gemma4.target}. Evidence: GEM-01_RECORD.md.

### CLS-021 — qwen3 short leg (REG-021) → closed by GEM-10, banked 2026-12-13
Tiled road wired below 1024 visible context, gated on the
shape's own tiled admission. Zen 4B F16 pp512 telemetry:
prefill_tiled ×288 / baseline ×0 (was the reverse on
pristine main); validate top-1 match at 512 and 1024;
chunked-prefill boundary test rc=0 with bit-identical F16
KV at 48-token windows; pp512 1303.53 → 1882.48 t/s
combined with CLS-022. Banking: 35cfba25 on
yrsa/gem-10-kernel-legs. Evidence: GEM-10_RECORD.md.

### CLS-022 — Below-floor GEMM leg (REG-022) → closed by GEM-10, banked 2026-12-13
Below-floor stageable F16 shapes (k%16==0) dispatch to the
hand WMMA kernel; dense_gemm telemetry names the path on
every F16 dispatch (production: hand_wmma ×504 +
hand_wmma_below_floor ×504, hipblas_rocblas ×0).
TestDenseWmmaBelowFloor rc=0. Stated remainder: k%16!=0
below-floor shapes stay on hipBLAS/rocBLAS (hard kernel
requirement), filed in GEM-10_RECORD.md +
DISPATCH_RULES.md. Banking: 35cfba25. Evidence:
GEM-10_RECORD.md.

### CLS-023 — FP16-acc MMQ rows (REG-023) → closed as UNREACHABLE by GEM-07, 2026-12-13
Three-leg probe: the ports' MMQ kernels are on serve/bench
paths and their runtimes call the MMQ C ABI, but every
tile_C typedef is int (9/9 sites in each port), no
tile<32,…> accumulator exists, and the shipped device code
holds only v_wmma_i32 instructions (deepseek 1260×,
qwen38 1584×; zero FP16 WMMA/MFMA on gfx1151). The
half2-D overloads can never be instantiated; the rows are
filed dead, no fix owed. Evidence: GEM-07_RECORD.md.

### CLS-024 — FORMAT-136-A/B decision (REG-024) → closed by GEM-07, 2026-12-13
F16-136's harness rebuilt and re-run under the flock on
cac865df; every number reproduces F16-136 exactly.
FORMAT-136-A: ADOPT (filed bounded format; WMMA half
fragments are hardware-forced input types). FORMAT-136-B:
REJECT (rounds FP32-resident softmax probs at
attention_wmma.hip.cpp:1263; D256 out_rel exceeds the
F16-131 hd256 bands by >4×); successor work named in the
record. Evidence: GEM-07_RECORD.md.

### CLS-025 — D=512 S·V band (REG-025) → closed by GEM-07, 2026-12-13
D=512 measured on the F16-130 protocol: scores max_abs
1.219167e-06 @T=32768 and 1.286205e-06 @T=65536 (D=128
control reproduced F16-130 magnitudes). Candidate band
2.8e-6 ADOPTED (2.07×/2.18× margin) and filed in
SV_ACCUM_D512.md. Caveat filed: the harness was rebuilt
from SV_ACCUM.md's method section (original sv130 source
lost); its P·V rows are declared not comparable to the
8e-8 P·V band. Evidence: GEM-07_RECORD.md;
SV_ACCUM_D512.md.

### CLS-026 — Accumulator census gaps G2/G3/G4/G6 (REG-026) → closed by GEM-12, 2026-12-13
All four triggers MET on cac865df: G6 SSM/DeltaNet (9
rows), G2 minimax_h3 media (12 rows), G3 NPU (5 rows), G4
CPU references (6 rows, in-library scope; standalone
reference dirs hold no compiled kernels). Supplement
totals: FP32-acc 26, Mixed 5, n/a 1, FP16-acc 0 — no
FP16-acc defect in any family; combined census 88 rows.
The entry re-arms only for a new family member entering a
shipped path. Evidence: GEM-12_RECORD.md;
ACCUM_AUDIT_SUPPLEMENT_GEM12.md (sha256 e58dc710…).

### CLS-027 — Flood excess connection drops (REG-031 / F16-158-D1) → closed by GEM-05, banked 2026-12-13
Root cause: reject_overloaded() closed without draining
the already-sent request; the kernel's TCP RST discarded
the 503 (29/76 rounds partial in F16-158). Fix in
src/core/http_server/src/connection.rs (+130/−1): drain
the pending request (bounded 64 MiB / 500 ms first-byte /
2 s stall), write the unchanged 503 contract, drain to
EOF. Re-run of the F16-158 chaos rig on the fixed tree:
48/48 excess cleanly refused (503×8 in 6/6 rounds), ZERO
URLError/connection-level drops; all non-flood incidents
graded as F16-158. Banking: 36640ae7 on
yrsa/gem-05-flood-refusal (ls-remote verified). Neighbour
collection (coordinator): the 5 GPU-ops reruns pass 5/5;
decode/prefill regression reruns timed out on flock
contention (1500 s ctest cap, never executed);
memory_regression's rerun failure is the stale-pid check
that CLS-020's fix removes. Evidence: GEM-05_RECORD.md;
~/src/gufo-f16-bench/gem05/ on purpleraider.

### CLS-028 — Persistent-kernel cosine + Phase 0 roofline (REG-034) → closed-by-evidence by GEM-08, 2026-12-13
(a) The 062A persistent schedule was never integrated and
the original pilot is lost; a faithful reconstruction from
F16-062_RECORD.md's spec is bit-identical eager-vs-persist
and measures cosine 1.000000000 vs the double-precision
CPU reference at d128/512/2048 (max_abs ≤2.47e-08) — the
0.695–0.738 band is localized to the lost pilot's shared
device-math/CPU-reference pair, discharging F16-062's
adoption-gate condition. (b) Phase-end roofline, Phase 0
fixture Zen IQ3_XXS on the current tree (gufo bench
--depth-curve -r 3, denominator 242.2 GB/s): d0 51.05 t/s
→ 35.2%; d512 34.2%; d2048 32.1%; d8192 26.1%; d24576
17.3% — inside the ±3% null band vs phase-start 36.1%.
Evidence: GEM-08_RECORD.md; ~/src/gufo-f16-bench/gem08/
on purpleraider.

### CLS-029 — No end-to-end batched-decode bench (REG-014) → closed by GEM-09, banked 2026-12-13
RunGemma4Bench (extensions/gemma4/drivers.cpp) no longer
rejects concurrency > 1: C>1 prefills C sessions of the
one model (pp aggregate) and generates through
Session::DecodeBatch — one shared verification forward
per step over the unfinished sessions — reporting tg per
user, the semantics the bench verb's help already
promises; C=1 legs byte-identical. Filed run on E4B F16
(pp128/tg128, depth 0, 3 reps, rc=0): pp128 C1 1133.16 ·
C2 1093.30 · C4 1100.08 · C8 1103.89 t/s aggregate;
tg128 per user C1 21.72 · C2 21.47 · C4 20.10 · C8 12.68
t/s (the C8 per-user decline is the measured end-to-end
behaviour of the batched verify road, filed as-is).
Banking: 674b0370 on yrsa/gem-09-serve-surface
(ls-remote verified). Battery: ctest -L gemma4 100%
passed of 65, 0 failed. Evidence: GEM-09_RECORD.md;
~/src/gufo-f16-bench/gem09/runs/bench_batched.log on
purpleraider.

### CLS-030 — No per-layer trace hook (REG-028) → closed by GEM-09, banked 2026-12-13
gemma4_gpu_probe --trace-out collects the teacher-forced
pass's residual after every layer via Model::SetTapSink
and writes gemma4_reference_probe's exact trace format
(header {layers, tokens, hidden}, then
[layer][token][hidden] FP32; single chunk only). Filed
run pair on one 24-token prompt, E4B F16: reference and
engine headers identical (42 layers, 24 tokens, hidden
2560); per-layer cosine ≥ 0.99999993; max_abs_diff
0.0026–0.0040 in the first layers, worst 0.0439 at layer
9 — the ladder localizing divergence, in action.
Banking: 382684dd on yrsa/gem-09-serve-surface
(ls-remote verified). Evidence: GEM-09_RECORD.md;
~/src/gufo-f16-bench/gem09/runs/{ref_trace.g4lt,
engine_trace.g4lt, trace_compare.log} on purpleraider.

### CLS-031 — Graph capture unreachable on the serve path (REG-032) → closed by design citation, GEM-09, 2026-12-13
Capture is unreachable by deliberate design on the fenced
serve path: (1) the TextModelRunner unconditionally
constructs a ContinuationAdapter (runner.cpp:233) and
binds it (runner.cpp:253); (2) its constructor installs
executor fences for the runner's whole lifetime
(continuation_adapter.cpp:380; cleared only in the
destructor, :383); (3) Executor::Forward admits a forward
to TryGraphForward — the only place attempts increments
(executor.cpp:1034) — only when fences_ == nullptr
(executor.cpp:1142); fenced decode/verify forwards take
the NoteFallback branch (executor.cpp:1172) and run
eager; (4) the runner's LogGraph comment states the
design verbatim (runner.cpp:888). Fresh confirmation on
251f2ad9 + GEM-09: the GUFO_GRAPH_DECODE=1 serve run
filed exactly the one FALLBACK line and no attempts,
request completed. An attempts>0 serve log would require
an engine change (fence-free serve decode) — F16-151's
flagged follow-on, not attempted. Evidence:
GEM-09_RECORD.md; ~/src/gufo-f16-bench/gem09/runs/
serve_gem09.log on purpleraider.

### CLS-032 — Core dispatch telemetry absent on gemma4 roads (REG-033(b)) → closed by GEM-09, banked 2026-12-13
New core emitter EmitProjectionDispatch
(src/core/hip/detail/dispatch_telemetry.hpp; event
"projection", fields rows/m/k/weightType/road).
Executor::Project, ProjectHalf and ProjectDraft
(extensions/gemma4/hip/executor.cpp) name the road taken
at all 18 terminal branches (packed_prefill_gemm,
dense_half_gemm, dense_f16_gemm,
batched_quant_gemm_prequantized, dense_gemv, wmma_gemv,
kquant_small_batch_double_stage, q8_0_small_batch_wide,
batched_quant_gemm_fp32, ggml_gemv, kquant_gemv,
half_gemv, unquantized_f16_gemm). Filed serve log
(GUFO_DISPATCH_TELEMETRY=1, one 32-token completion,
HTTP 200): 4,851 gufo.dispatch records, all road
half_gemv — correct for the F16 rung, whose projections
all cross ProjectHalf; zero records stood before.
Banking: 57fc7802 on yrsa/gem-09-serve-surface
(ls-remote verified). With REG-033(a) closed by GEM-01,
REG-033 is fully closed. Evidence: GEM-09_RECORD.md;
~/src/gufo-f16-bench/gem09/runs/{serve_gem09.log,
dispatch_count.txt, dispatch_sample.txt} on purpleraider.

### CLS-033 — F16-045R rollback window (REG-016) → closed by time, 2026-12-13 22:03 EST
The window closed by its stated clock. Verified live on
purpleraider by the Gemma4 keeper at 2026-12-13
22:03:32 EST: resident supervisor pid 3207193 alive
(etime 3d00h00m, systemctl MainPID 3207193, ActiveState
active), never touched; drop-in
60-f16-045r.conf still present at
/etc/systemd/system/gufo-resident.service.d/; no rollback
was executed under the F16-045R runbook and no work is
owed. Change B (default-rung → E4B F16) was never
executed; the resident default stays 26B Q8_0, and any
default-rung decision remains Volmarr's alone.
Evidence: F16-045R_RECORD.md; CAMPAIGN_STATE.md Gemma4
keeper tick 2026-12-13 22:03 EST.

---

*Registry compiled by the F16-181 crew, 2026-12-11. Sources
swept: CAMPAIGN_STATE.md (full), roadmap Phases 11–12,
CLAIM_AUDIT.md, LESSONS.md, F16-176/F16-144/F16-100 remainder
lists, PREFILL_SHAPES_FINAL.md, UPSTREAM_SYNC_2026-12-03.md,
and the per-slice records cited in each entry. CAMPAIGN_STATE.md
was not edited by this slice; the keeper files the banking
entry from F16-181_RECORD.md.*

---

## 4. C5-R verification addendum (2026-12-18, fork main 4ce0e42c)

Banked by crew C5-R (Ugla swarm, replacement coordinator for C5)
on 2026-12-18. This addendum is why this updated registry copy
now lives in the repo: the in-repo copy at fork main 4ce0e42c
was still the stale F16-181 original (34 open / 8 closed,
sha256 644c5c31…), while every closure recorded in §3 above
had already landed in main. Verified from disk on purpleraider
against fork main 4ce0e42c (git ls-remote verified 2026-12-18
06:23 EST). Ancestor checks are `git merge-base --is-ancestor`
against fork/main.

### Gemma4-model entries (the 9 of §2 that name Gemma4 models)

- REG-001 — CLOSED (CLS-010). F16-172 vision-gate correction
  e0c957a5, merged cac865df — ancestor of main, verified.
- REG-002 — CLOSED (CLS-009). F16-187 heal e3ff20ac, merged
  b53fd8d7 — ancestor of main, verified.
- REG-003 — CLOSED (CLS-011). F16-188 intrinsic-to-artifact
  verdict + `--raw` framing workaround, per §3.
- REG-007 — STILL OPEN (STANDING). Re-verification at
  34c8b153 was attempted by the original C5 crew's driver4
  (bench c5-reg007/run4.log): 58+ flock attempts from
  2026-12-18 05:41 EST, result NEVER_RAN — GPU flock
  starvation under swarm load, not a test outcome. The entry
  stays standing: never counted as growth, never assumed
  fixed. Re-run owed when the flock drains.
- REG-008 — CLOSED (CLS-014). GEM-02 86c020ae — ancestor of
  main, verified; per-layer FFN widths live in
  extensions/gemma4/config.cpp (PerLayer feed_forward_length,
  Config::ffn_sizes) at main.
- REG-009 — CLOSED (CLS-015). GEM-02 86c020ae, same commit.
- REG-010 — CLOSED (CLS-016). GEM-02 86c020ae, same commit.
  The §2 text's Q4_0_4_4 dtype is the F16-032 census error:
  the real E2B tensor is BF16, and the admission set at main
  is F16/BF16/Q4_0_4_4 with BF16 converting at upload.
- REG-027 — STILL OPEN. GEM-08's 2026-12-13 trigger
  measurement reproduced the near-tie flip (see §2). The
  original C5 crew's re-run at 34c8b153: run 1 failed before
  measurement (serve-side failure; divergence output empty),
  run 2 has sat in the GPU flock queue since 2026-12-18
  05:50 EST with no measurement yet. No fix attempted: the
  filed fix is a verify-forward engine change, not a serve
  knob. Evidence: bench c5-reg027/.
- REG-030 — STILL OPEN, partially re-verified at 34c8b153 by
  the original C5 crew (bench c5-reg030/): stories260K still
  refuses — `Error: unsupported model architecture for
  prompt` (flock-held run, LOAD_EXIT=1); synth512 still
  refuses — `llama tokenizer: unsupported tokenizer.ggml.model
  'llama' (gpt2 only)` (LOAD_EXIT=1). The E4B ultra Q8_0 load
  attempt has still never run: three drivers starved on
  `flock -n`, and driver4 sits in the blocking flock queue
  since 2026-12-18 06:08 EST. E4B leg remains owed.

### Also confirmed against this copy

- REG-016 — CLOSED BY TIME (CLS-033), window expired
  2026-12-13 22:03 EST; no rollback executed.
- REG-033 — FULLY CLOSED (CLS-020 part (a), CLS-032
  part (b), GEM-01 4f399129 + GEM-09 57fc7802, both ancestors
  of main, verified).
- Still-open count after this sync: 9 entries overall
  (REG-005 narrowed, REG-007, REG-012, REG-013, REG-017,
  REG-020, REG-027, REG-029, REG-030), of which the
  Gemma4-model entries are REG-007, REG-027, REG-030.

## 5. C5 verification addendum (2026-12-18, later same day — completes §4)

Banked by the original crew C5 (Ugla swarm) on 2026-12-18, on top of
the C5-R sync (§4). §4 was written while three C5 runs were still
flock-queued; all three have since completed, and the remaining open
entries were verified from disk. This section supersedes §4 where
they differ. Base: fork main 4ce0e42c (slices verified at 34c8b153;
the 34c8b153..4ce0e42c delta is docs-only).

### The 25 closures (§3, CLS-009..CLS-033)

Independently reconciled entry by entry against bench evidence and
git ancestry (bench c5-registry-reconciliation.md, sha256
ce2c4a96…): 25/25 PROVEN, 0 unproven. Caveats that travel with the
closures: REG-002 closed under Volmarr's restated gate only (teacher-
forced top-1 571/574 + the 3 named exceptions; the original
574/574-CLEAN bar is not met — prose diverges at token 16).
REG-003 closed under the intrinsic clause only (raw battery
degenerates, chat CLEAN; the CLEAN leg ran 123 words EOS-short,
accepted by the F16-141 precedent). REG-001 closed by substitute
proof + main-agent ruling 2026-12-12 (client-artefact proof: the
baseline hash includes the client-written "OK: " prefix; VISION_
VERDICT PASS on re-run) — its literal filed trigger (a bisect of
fe71fccb..ac806793 naming the moving commit) was never executed
(0 steps; the good endpoint does not reproduce), and the bench
trees vision172/ and gufo-f16-bisect172 are ABSENT on disk as of
2026-12-18. REG-011 verified-standing. REG-016 closed by time only
(rollback window expired 2026-12-13). REG-022 leaves the k%16!=0
remainder filed. REG-025 rests on a rebuilt harness. REG-032's
closure is a proven untestability-by-design citation (its trigger
never met). REG-034(a) is a reconstruction; the original pilot is
lost. F16-188 (REG-003's slice) has no git presence — no remote
branch, no commits; its closure rests on heal188/ bench evidence +
the CLS-011 record, not a banked slice. F16-187 (REG-002) is fully
proven in git (e3ff20ac → merge b53fd8d7, ancestor of main).

### The 9 still-open entries — verified 2026-12-18

- REG-005 — STAYS OPEN, narrowed to a dormant remainder. The lost
  bench trees are confirmed lost (baseline/, raw/, census-f16-009/,
  rig/, spec101/, parity/ absent everywhere incl. the retained
  btrfs snapshot; no archives). NEW LOSSES since the F16-178 audit:
  final174/ and verify177/ (recorded surviving 2026-12-11) and
  gem04/ (banked 2026-12-13) are also absent today. The 9-vs-9
  greedy hash divergence (F16-012 §7 vs final174 §9) is confirmed
  9/9 DIFFER with full values in both published tables, and GEM-04
  proved the difference class is a format artefact (timing lines
  embedded in the hashed files): generation text byte-identical
  9/9 final174 → cac865df. A file-level verdict against F16-012 is
  permanently unexecutable (its archive is gone); no open item
  needs any of the 40 TRACED-WITH-NOTE claims (trigger NOT MET for
  any). Do not close, do not re-measure now. The "166 TRACED"
  figure should be re-audited before reliance, given the
  final174//verify177 loss.
- REG-007 — VERIFIED STANDING (completes §4's NEVER_RAN). Live
  ctest at 34c8b153 (worktree gufo-c5-reg007, campaign build-gpu
  configure): gemma4.artifact FAILED with the exact documented
  line "FAIL: 31B dimensions", ctest exit 8 (bench
  c5-reg007/ctest8_run1.log) — same shape as the F16-159 allowed
  set; no pass, no shape change, no re-open trigger. Trap noted:
  the gpu-test preset build excludes the gemma4 extension and
  reports "No tests were found" with exit 0 — a false pass; the
  campaign configure is the only valid road for this check.
- REG-012 — Trigger NOT MET, verified at 34c8b153: every Gemma4
  decode-path kernel still takes position by value (kernels.hpp,
  qkv_post.hip.cpp, kernels.hip.cpp, attention_wmma.hip.cpp; the
  host executor fills first_position before every launch). No
  device-side position load exists in extensions/gemma4/hip/.
  (Qwen-family kernels do dereference start_pos in-kernel — a
  different family's engine, out of this entry's scope.)
- REG-013 — Filed state still accurate, verified in code: the sole
  production read of GUFO_GRAPH_DECODE is GraphDecodeRequested()
  (graph_telemetry.hpp:66-68, exactly "1"), sole caller
  executor.cpp:505 (MoE excluded); graph_enabled_ defaults false;
  LESSONS.md C6 (−5.2%/−6.3%, opt-in, default OFF) matches the
  code. The F16-054 re-measurement rig is reconstructed and ready
  (bench c5-reg013/run_reg013_remeasure.sh + PROTOCOL.md) but is
  NOT owed while REG-012's trigger is unmet. F16-054_RECORD.md is
  absent from the current tree (cited by this registry and
  LESSONS; survives only in the VM campaign folder).
- REG-017 — Trigger NOT MET; divergence stands, re-measured today.
  UPSTREAM_SYNC_2026-12-03.md does not exist anywhere in repo
  history (record-repair item). Upstream from disk: gufo-org/gufo,
  v0.39.0 = ca42c176, upstream/main = c543aa52, merge-base
  00fd89c5. Trial merges (scratch, aborted, clean): v0.39.0 —
  595 renames, 58 unmerged paths, 59 conflict lines, 10/105
  F16-modified files conflict at original paths + 4/27 at moved
  paths; upstream/main is worse (692 renames, 150 unmerged,
  163 conflict lines, 31/105 + 7/27). Neither upstream ref keeps
  the C/C++ engine paths. Logs: bench c5-merge-*.log,
  c5-conflicts-*.txt.
- REG-020 — Trigger NOT MET, stays open unchanged. S1 shape
  (llama 8h/4kv/head_dim 8, stories260K F16) dispatches on current
  main to the scalar fallback AttentionKernel<0>: the GQA road
  declines (head_dim != 128), the F16-091 batched road declines
  (64/96 only), the templated set is {64,96,128,256}. The
  telemetry surface exists and would name "llama_generic",
  fallback=true. A live run remains impossible — the fixture is
  load-blocked (see REG-030). Citations PREFILL_SHAPES_FINAL.md
  and F16-100_RECORD.md do not exist as files; content is
  consolidated in docs/internal/PREFILL_SHAPES.md.
- REG-027 — STAYS OPEN: THE FLIP REPRODUCED (completes §4's
  queued run). Protocol executed at 34c8b153 (bench c5-reg027/,
  REG027_RECORD.md): AR leg 3/3 one hash (d3749c7d…); MTP leg
  274 draft-trace cycles, bit-match 0/8; divergence at generated
  token index 10, AR top-2 margin 0.0295 nats (" points" vs
  " pieces") — the filed WS3-C1 signature (same index, 0.0292
  nats). A reproduced near-tie flip keeps this entry open.
- REG-029 — Trigger NOT MET. No record written after F16-144
  quotes any path outside o_proj/lm_head at production N; the
  five re-filed bands (2.9e-05/6.1e-05/4.6e-05/2.0e-04/5.8e-05)
  appear post-144 only in NUMERICS.md, OPROJ_LMHEAD_ACCUM.md and
  this registry. The Q4 campaign's oracle-gate tables are a
  different family's filing system, not a quoting. Stands as a
  scope guard; nothing is owed by any existing record.
- REG-030 — PARTIALLY CHANGED (completes §4's owed E4B leg).
  stories260K: refusal re-proven at 34c8b153 verbatim —
  "Error: unsupported model architecture for prompt", exit 1
  (bench c5-reg030/stories260k-load.log; sha 57a81ed1… matches
  pin). synth512: refusal re-proven verbatim — "llama tokenizer:
  unsupported tokenizer.ggml.model 'llama' (gpt2 only)",
  tokenizer.cpp:343, exit 1 (synth512-load.log; sha 3d699c2a…).
  E4B ultra Q8_0: THE LOAD BLOCK IS LIFTED — at 34c8b153 the
  fixture (sha 9901800b…, matches pin) now LOADS, rc=0, model
  load 0.75 s (bench c5-reg030/e4b-ultra-load.log, driver4 log
  2026-12-18 08:05 EST); the F16-003 refusal ("shared_kv_layers
  =18 disagrees with the attn_k tensors at layer 24") no longer
  reproduces. The 8-token output was degenerate — load success
  is not a coherence grade; the fixture graduates from the
  load-block list only, and a coherence/battery pass is the
  next step before any S-series use. Entry stays open on the
  two remaining blocked fixtures.

### Founder-gated items

F16-182 (resident execution) and F16-183 (default rung) are not
registry entries and were not touched by this crew, per the
founder gate.
