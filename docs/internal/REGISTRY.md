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

**Counts: 34 open entries (§2), 8 closed entries (§3).**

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
- **Status:** OPEN — gate FAIL stands, slice NOT banked; per
  the 2026-12-10 ruling, no re-baseline without a bisect.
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
- **Status:** SCHEDULED — Phase 12, F16-187.
- **Re-open trigger:** F16-187 runs; the entry closes only
  when `gemma4.kv_q8_recheck` grades CLEAN unmodified on the
  healed path (no divergence, no non-finite logits) with the
  F16-142 numerics + F16-138 determinism batteries holding.

### REG-003 — Gemma 26B-A4B Q8_0 word-1 collapse → F16-188
- **What:** the 26B-A4B Q8_0 fixture collapses into a
  single-word "is" loop from word 1 (loop score 0.9995,
  period 1). Whether it shares the F16-139-D1 root is NOT
  established.
- **Evidence:** F16-141_RECORD.md; F16-144 remainder 4.
- **Status:** SCHEDULED — Phase 12, F16-188.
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
- **Status:** OPEN.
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
- **Status:** OPEN — recovery is not a road; re-measurement
  is the only road back (F16-178's filed finding).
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
- **Status:** STANDING / OPEN upstream-side.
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
- **Status:** OPEN — non-PLE-path gap; the PLE path itself
  passed at E2B geometry on the synthetic battery.
- **Re-open trigger:** the real E2B artifact loads past
  config admission unpatched; check = a load run of the E2B
  artifact (sha256 `22f65f11…`) reaching weight binding.

### REG-009 — F16-032 R2: E2B shared-KV cross-check assumption
- **What:** `config.cpp` shared-KV cross-check (F16-017)
  assumes shared layers are the tail with no attn_k tensors;
  E2B declares shared_kv_layers=20 yet carries attn_k on all
  35 layers (disagreement first at layer 15).
- **Evidence:** F16-032_RECORD.md (R2).
- **Status:** OPEN.
- **Re-open trigger:** the cross-check admits the real E2B
  declaration without a patched copy; check = CONFIG_OK on
  the unpatched artifact metadata.

### REG-010 — F16-032 R3: E2B per_layer_model_proj dtype
- **What:** `weights.cpp:60` `kPleModelProj = {kF16}` and the
  `hip/executor.cpp` PLE gate require per_layer_model_proj
  F16; the E2B artifact's is Q4_0_4_4. (Its PLE table Q8_0 is
  admitted; only this tensor blocks.)
- **Evidence:** F16-032_RECORD.md (R3).
- **Status:** OPEN.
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
- **Status:** OPEN (unowned, cosmetic-serve class).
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
- **Status:** OPEN.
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
- **Status:** OPEN.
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
- **Status:** OPEN.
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
- **Status:** OPEN (disposition unproven — stated plainly,
  not assumed closed by Phase 7's completion).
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
- **Status:** TIME-BOUND — open at this registry's date
  (2026-12-11).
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
  accident).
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
- **Status:** OPEN.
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
- **Status:** OPEN (one-line tooling fix, unowned).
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
- **Status:** OPEN.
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
- **Status:** OPEN (loud fallback, by design until a slice
  owns the short leg).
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
- **Status:** OPEN.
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
- **Status:** OPEN.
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
- **Status:** OPEN.
- **Re-open trigger:** a record deciding adopt/reject for
  each of FORMAT-136-A and FORMAT-136-B with a measurement;
  check = the decision record exists in the campaign folder.

### REG-025 — No D=512 attention-scores precision band filed
- **What:** the S·V accumulation filing covers D∈{64,128,
  256} at the filed band and D=512 lacks a filed band
  (candidate 2.8e-6 stands in SV_ACCUM.md, unadopted).
- **Evidence:** F16-144_RECORD.md remainder 5 (F16-130).
- **Status:** OPEN.
- **Re-open trigger:** a D=512 S·V measurement run on the
  F16-130 protocol; check = the resulting band line filed in
  a successor to SV_ACCUM.md.

### REG-026 — Accumulator audit gaps G2/G3/G4/G6
- **What:** the F16-129 census did not cover media kernels
  (G2), NPU (G3), CPU references (G4), or SSM/DeltaNet (G6).
  (G5 was closed by F16-137 — see §3; G1 is REG-023.)
- **Evidence:** F16-144_RECORD.md remainder 6.
- **Status:** OPEN (coverage gaps, stated not hidden).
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
- **Status:** OPEN.
- **Re-open trigger:** a verify-forward bit-match measurement
  (the filed 250-cycle draft-trace protocol) run on the
  current tree; check = its record — bit-match closes the
  entry, a reproduced flip keeps it open with new evidence.

### REG-028 — Residual-ladder limitation: no per-layer trace hook
- **What:** the residual/error ladder work has no in-engine
  per-layer trace hook, limiting how finely residual error
  can be localized inside the engine.
- **Evidence:** F16-144_RECORD.md remainder 7.
- **Status:** OPEN.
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
- **Status:** OPEN.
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
- **Status:** OPEN.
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
- **Status:** OPEN (named follow-on slice owed).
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
- **Status:** OPEN.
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
- **Status:** OPEN.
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
- **Status:** OPEN.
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

---

*Registry compiled by the F16-181 crew, 2026-12-11. Sources
swept: CAMPAIGN_STATE.md (full), roadmap Phases 11–12,
CLAIM_AUDIT.md, LESSONS.md, F16-176/F16-144/F16-100 remainder
lists, PREFILL_SHAPES_FINAL.md, UPSTREAM_SYNC_2026-12-03.md,
and the per-slice records cited in each entry. CAMPAIGN_STATE.md
was not edited by this slice; the keeper files the banking
entry from F16-181_RECORD.md.*
