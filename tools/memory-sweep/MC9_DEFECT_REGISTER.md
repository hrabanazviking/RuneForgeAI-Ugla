# MC9 Defect + Open-Item Register — M5 acceptance sweep staging

Compiled by W18, 2026-12-19, from W13_E2E_NOTES.md, W14_PREFLIGHT_VERIFICATION.md, W14_WIRING_CHECKLIST.md, W8_HARNESS_NOTES.md. Verbatim in substance from the source notes. No engine runs / builds / GPU work in this staging pass.

## Defects

### W13 D1 — rung_tracker timeline.json schema vs crit_shed_return loader mismatch (STANDALONE path)
W9 rung_tracker's timeline.json schema vs W11 crit_shed_return.py loader mismatch — W11 standalone on a tracker-processed run dir silently degrades (cannot judge exits). The ASSEMBLED pipeline is fixed via the adapter in checker/__main__.py (shed_results(), lines 77-89) and E2E-verified. The standalone-use fix is an OWNER CALL for MC10: either W9 emits log lines + manifest dict + primary column into timeline.json, or W11 stops preferring timeline.json.

### W14 D1 — harness has NO preflight-only mode
The harness has NO preflight-only mode; --dry-plan prints the plan and exits 0 WITHOUT running any gate, so its exit code can be misread as readiness. Recommendation: land a --preflight subcommand at arm time; W14's isolated-preflight method is the interim procedure.

## Premises / banking gaps

### W14 P-1 — MC1 evict-sampler banking evidence incomplete
MC1's evict-sampler.sh EXISTS on disk at ~/src/gufo-m1-evict/tools/cache/evict-sampler.sh, committed on LOCAL branch yrsa/m1-evict-sampler @ 98117b85, but git ls-remote fork for that branch returns EMPTY — not yet pushed; run-book §2(f) banking evidence incomplete. Ask stands for MC1/MC10.

### W14 P-2 — CAP_LIVE_LIMIT_PATH is no longer empty (O2 premise stale)
CAP_LIVE_LIMIT_PATH is no longer empty (O2 premise stale): sweep.env line 34 already names /sys/kernel/debug/dri/0000:c4:00.0/amdgpu_gtt_mm (wired after W16's notes were written; coordinator-named, live-verified 2026-12-19). The live size: field reads exactly 85899345920 bytes = 80 GiB == CAP_GIB, so the CAP gate passes today.

## Open items / unratified parameters

### W8 O3 — restore-rate abort threshold unratified
Restore-rate abort threshold defaults to 10x THRASH_PER_S (500/s), labelled harness_default_10x_thrash — unratified, needs MC8/W16 ratification.

### W13 minor seams
- S3: tracker output inside a sweep dir would load as a bogus run.
- S5: series.Config vs W11 load_config key asymmetry — no divergence on the real sweep.env.

## Standing ratification asks
- MC8 R1-R9 (incl. R2 counter source — no specced KFD/SVM counters exist on this kernel per MC1-W2).
- MC4 rung-token spelling.
- MC6 log formats for kv-shed / trim / dtype lines.

## Owner calls summary
- MC10: W13 D1 standalone-use fix (direction choice above).
- MC10 / MC1: W14 P-1 sampler branch push + §2(f) banking evidence.
- Arm time: W14 D1 --preflight subcommand.
- MC8/W16: W8 O3 restore-rate threshold ratification.


---

## Addendum — W19 adversarial review findings (2026-12-19, coordinator-folded)

Source: `W19_ADVERSARIAL_REVIEW.md` (444 lines, sha256 df6d6effc4e038cd488724140510663cf950ff5aec3547adc250051840e7d2ca). Both synthetic suites re-ran live under W19: selfcheck PASS, E2E VERIFY PASS. The assembled checker is fail-safe on synthetic evidence; the defects below are in the harness/evidence bridge around it.

### F1 — CRITICAL (arm-time crew): harness speaks CHAT completions to raw-counted fixtures
`post_chat()` in m5-sweep.sh POSTs to `/v1/chat/completions` for UP, DOWN and IDLE; no raw `/v1/completions` call exists in the harness. The chat template adds a measured +13 tokens (W4, soak146), so the run-book acceptance `counted == server_verified == target` can never hold on the judged path and the depth axis is shifted. Run book §2(e) contradicts itself in one sentence. FIX: switch the judged path to raw `/v1/completions` before any judged run.

### F2 — CRITICAL (arm-time crew): sequence.json never consumed; harness run layout unloadable by the checker
The string `sequence` appears nowhere in m5-sweep.sh / checker / check_config. The harness derives DOWN legs from manifest.tsv only (single settle, short only last; no interleaves, no per-step timeouts, no FAILED_TO_DESCEND, no idle-extension, no UP-1 90 s steady). Compounding: the harness's flat `runs/<run-id>/` layout and `manifest-*.txt` (ISO stamps, zero W5 §1 contract fields) cannot be loaded by the checker as a sweep at all — fail-safe (INCONCLUSIVE), but no judgeable run can be produced today. FIX: sequence adapter + per-step manifest stamps + harness↔checker manifest/layout bridge, proven on a synthetic harness-layout fixture before firing.

### F7 — HIGH (MC1/MC10): sampler unpinned and unpushed; HEAD moved since W14
Disk file matches the current local HEAD blob exactly (both sha256 f824de9c1e12fbab5e53e5f6310466aec7c5b1613f8ce0ac86255fd8ecb72581), but HEAD has already moved from W14's 98117b85 to 0fda1546, `git ls-remote fork` for yrsa/m1-evict-sampler is still empty, and nothing in preflight/manifest/checker pins a hash or commit (preflight checks only `-x`). A sampler change before a judged run would be invisible in every verdict artefact. FIX: push the branch, complete run-book §2(f) evidence, then pin sha256+commit in sweep.env/preflight.

### F3 — MEDIUM (MC4/arm-time): E4 has two dead arms on real data
E1–E4 are correctly implemented in crit_shed_return.py, but the real sampler prints bare timestamp-less start/stop markers (evict-sampler.sh lines 107/378), so E4's sampler-stop arm never parses on real runs, and harness manifests carry no `t_run_end` — two of four E4 arms are dead outside synthetic fixtures.

### F4 — MEDIUM (arm-time): unqualified PASS surfaces
verdict.json carries UNRATIFIED_PARAMETERS, but verdict.md's headline is an unqualified `# Overall verdict: PASS` (flag only at line 69), and standalone crit_shed_return.py printed a fully unlabelled PASS under W19's probe. PARAMS_RATIFIED is an unguarded config key. FIX: qualify the headline and standalone output until MC8 ratifies.

### F5 — MEDIUM (MC8, R2 ruling): criterion (e) PASSes on usage alone with the primary counter dead
Mutant B re-run: (c)/(d)/(f) INCONCLUSIVE with the primary unavailable, but (e) PASSed on usage-only evidence with the primary unavailable for the whole run — in tension with a plain reading of W5 §3.3. Bounded (the sweep overall still cannot PASS), but MC8 must rule whether (e) may PASS without the primary.

### F6 — MEDIUM (arm-time): fixture-path and generator-assert defects
Harness fixture paths are CWD-relative bare filenames — every depth would abort `fixture_file_missing` when launched from mc9/. gen_fixtures.py's oracle assert (`or TARGET_REC < n_records`) is a tautology that can never fire. manifest.json claims `oracle_tail_included: true` for the short fixture; verified false (oracle question present, HARROW-1007 count 0; large fixtures exactly 1 each) — the short leg still serves interleave-liveness + idle-probe purposes, never an oracle-answer check. W19's independent tok_tool recounts matched manifest.tsv exactly (32k = 32768, short = 128); tok_tool `make` is fail-closed.

### Further W19 notes
- --dry-plan D1 stands; check_config.py also exits 0 while GUFO_BIN is absent entirely (not a REQUIRED key) and EVICT_SAMPLER is ALLOW_EMPTY; run book §5.2 still carries stale 20 s/60 s prose vs W18's 45/120 defaults (documentation drift, fix at arm time).
- CAP arithmetic GUARDED: exact Fraction in check_config; float-ratio comparisons in the checker (boundary error ~1.3e-11 at CAP 80 GiB). Caveat: rung_tracker hardcodes the 0.12/6 GiB reserve literals instead of reading config.
- Rung spelling GUARDED: both spellings accepted, tracker records rung_spellings_seen; a third spelling fails safe to INCONCLUSIVE.

### W19 closing judgement (verbatim)
"This package is NOT safe to fire the moment M1–M4 land and ratifications close — not because its checker is permissive (the assembled checker is, on synthetic evidence, genuinely fail-safe: termination exits FAIL, unavailable primary INCONCLUSIVEs (c)/(d)/(f), unratified flags ride in verdict.json), but because the judged path and the evidence bridge are not yet the things the checker was proven against: the harness speaks chat completions to raw-counted fixtures (F1), produces runs in a layout and manifest format the checker cannot load (F2), and draws its sampler from an unpinned, unpushed branch (F7). Firing on M1–M4 + ratifications alone would produce, at best, an INCONCLUSIVE sweep misread as a near-miss, and at worst a +13-shifted depth axis argued into a PASS. The checker core is ready to be trusted; the package around it is not yet ready to be fired."

### Pre-fire requirements (W19's 9, owned)
1. Arm-time crew: raw-completions switch (F1). 2. Arm-time crew: sequence adapter + harness↔checker manifest/layout bridge, proven on a synthetic harness-layout fixture (F2). 3. Arm-time crew: --preflight subcommand (W14 D1). 4. Arm-time crew: fixture-path, gen_fixtures assert, verdict-headline fixes (F4/F6) + run-book §5.2 prose sync. 5. Arm-time crew: 500k serve-YaRN leg + GUFO_BIN naming (with MC10). 6. MC1/MC10: push sampler branch, complete §2(f), pin sha256+commit (F7). 7. MC8: R1–R9 ratifications incl. the F5/R2 ruling. 8. MC4: canonical rung spelling + transition/shutdown formats (F3); MC6: trim/kv-shed/dtype log formats. 9. MC10: W13 D1 direction (standalone W11/timeline schema).

---
## MC9-R addendum — 2026-12-19 (replacement coordinator)
- F1 FIXED: judged path is raw /v1/completions; UP aborts unless server prompt_tokens == fixture tokens.
- F2 FIXED: sequence.json adapter consumed (per-step stamps, FAILED_TO_DESCEND); per-depth checker-native layout + manifest.json bridge; proven on synthetic layout + SELFCHECK PASS + E2E VERIFY PASS.
- W14 D1 FIXED: real --preflight subcommand, fails closed, GUFO_BIN required, sampler pinned. PREFLIGHT PASS 2026-12-19.
- F7 CLOSED by integration: sampler in fork main a7ad33ff, sha256 f824de9c... pinned in sweep.env.
- F3 PARTIALLY FIXED: t_run_end stamped; timestamped sampler-stop bridge line appended (labelled). E3 progress fields verified present in real http completed lines.
- F4 FIXED: verdict.md headline qualified with UNRATIFIED_PARAMETERS while flags stand.
- F5/R2 RULED by MC9-R: (e) INCONCLUSIVE when primary unavailable whole run; checker implemented + E2E expectation updated with ruling note.
- F6 FIXED: fixture paths joined to FIXTURES_DIR; gen_fixtures oracle assert repaired; manifest.json oracle_answer_included per fixture (short=false).
- W13 D1 RULED by MC9-R: standalone judges raw evidence like the assembled path (timeline.json only when no CSV).
- W8 O3 RULED: 500/s restore abort = safety tripwire only, never criteria evidence.
- NEW BLOCKER (pre-flight leg, 2026-12-19): integrated serve CANNOT load the campaign GGUF at any context. Loader probes qwen4exp arch to the Qwen3.8-Flash-Next provider, whose Validated() profile demands 48 layers / hidden 2560 / 24 heads / 512 experts x10 / head_dim 256; the Heretic GGUF is 40 layers / hidden 2048 / 16 heads / 256 experts x8 (GGUF metadata read directly). Load fails "unsupported Qwen3.8-Flash-Next kernel geometry" at context 40960 and 532480 alike (preflight-leg/engine.log). Also corrected en route: native context is 1048576 (not 262144); --enable-yarn at 532480 is a hard load error; YARN_524288=0, NATIVE_CONTEXT=1048576 in sweep.env.
- M5 VERDICT: INCONCLUSIVE — BLOCKED at the serve/model road. The sweep did not fire; no synthetic result is ladder evidence. Unblocking requires an engine-side fix (provider routing or a Flash-Next geometry profile for the 35B-A3B qwen4exp shape) — a new slice for Yrsa/Volmarr to assign, outside MC9-R's harness mandate. Harness+checker NOT banked to tools/memory-sweep/ (banking is PASS-gated per W17).
