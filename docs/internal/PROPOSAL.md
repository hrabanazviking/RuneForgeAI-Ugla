# PROPOSAL.md — F16-182 resident proposal (PREPARED, NOT EXECUTED)

**Slice:** F16-182 — Resident proposal (Volmarr's decision),
Phase 11. **Date:** 2026-12-11 EST. **Machine:** purpleraider
(homelink-775910, ROG Flow Z13, gfx1151).

**GATE STATEMENT — read first.** This document is a proposal
only. Nothing in it has been executed, applied, installed,
restarted, reconfigured, or prepared on the machine: no
drop-in was created, no binary was installed, no config was
changed anywhere. Execution of any item below awaits
Volmarr's explicit word, under Phase 2's law (the F16-045
gate). The resident was touched by read-only checks only.

## 1. Current resident state (verified live, this slice)

Verified read-only on purpleraider, 2026-12-11 ~11:45 EST:

- **Supervisor:** pid **3207193**, alive, etime 13:42:59 at
  first check — `/usr/bin/python3
  /home/volmarr/.local/lib/gufo-resident/gufo_supervisor.py`,
  listening on 127.0.0.1:11435. No engine child was running
  at check time (the supervisor spawns it on demand;
  `GUFO_IDLE_UNLOAD=1200`, `GUFO_KEEP_ALIVE=1800`).
- **Engine binary in force:** the supervisor's own
  environment (`/proc/3207193/environ`) carries
  `GUFO_BIN=/home/volmarr/.local/lib/gufo-resident/gufo-main-ac806793`.
  The file's sha256, re-computed this slice:
  `0eefc889c0ac18dbbd4154e500e47fb8536de6e890f98046b99bd008fc1b826c`
  — identical to the F16-045R install pin.
- **Source of that binary:** Ugla main @
  `ac80679384066534e8f5b13881eddf94d0321031` (through
  F16-171), installed 2026-12-10 by F16-045R under
  Volmarr's word, via drop-in 60-f16-045r.conf.
- **Config in force** (supervisor environment +
  `~/.local/lib/gufo-resident/profiles.json`, both read this
  slice): default model
  `gemma-4-26B-A4B-it-heretic.Q8_0.gguf`;
  `GUFO_SPECULATIVE=mtp` with the 26B MTP drafter +
  mmproj (BF16) in the profile;
  `GUFO_CACHE_RAM_BYTES=8589934592` (8 GiB);
  `GUFO_CONTEXT_TRIM=oldest`. Change B was **not** executed
  at F16-045R — the default remains the 26B Q8_0.
- **Machine:** up 26 d 15 h 46 m, load ~0.00–0.06,
  MemAvailable **120,344,172 kB** (~115 GiB) at check.

## 2. The campaign's final build

- **Ugla main @ `d63d162267194843de603a67a4672ad7f43fc75c`**
  (ls-remote verified this slice; unmoved by this slice).
- That tree is the F16-174 final tree `ac806793` **plus
  exactly one merge**: the F16-176 Phase 10 close-out, whose
  only content is one campaign state file
  (`extensions/gemma4/campaign/STATE.md`, +14/−1 lines;
  commit `0c3f4c04`, merged as `d63d1622` — diff-stat
  re-verified from disk this slice). **No engine code differs** between the
  resident's source tree and current main (VERIFICATION.md
  §1, F16-177 — the independent verification crew's finding,
  from a fresh worktree and fresh build).
- Reference build of current main (F16-177 verify build,
  `~/src/gufo-f16-verify177/build-gpu/gufo`): sha256
  `b8db25f8af6af3909c9c557b7fcf697200467e8527aea14e4eabeb5cb746f762`.
- FINAL_TABLE.md itself was measured on a bench build of
  `ac806793` (sha256 `e22112996d37161f20de825e072ca898fbf25d7e1ed1af2aea7405cc7825470e`,
  FINAL_TABLE.md header) — same source tree as the
  resident's installed binary, a different build instance.

## 3. The delta — stated plainly

**The resident already runs the campaign's final engine
code.** F16-045R (2026-12-10, Volmarr's word) flipped the
resident to main @ ac806793, and everything banked since
(F16-173 battery, F16-174 table, F16-176 close-out,
F16-177…181) is measurement, documentation, or registry
work — no engine-code slice has landed on main after
ac806793. There is therefore **no performance flip left to
propose**: a binary rebuilt from d63d1622 would be the same
engine code the resident already serves.

What genuinely remains for Volmarr's decision is two
items, kept separate exactly as the runbook keeps them:

### P1 — Provenance install (OPTIONAL, zero expected gain)

Install a binary built from Ugla main @ d63d1622 so the
resident's source pin equals the main head exactly, instead
of differing by one documentation-only merge.

- **Expected performance gain: none.** The engine code is
  identical; any measured difference would be build noise
  inside the campaign's ±3% contention band (F16-010 rig).
  This item is provenance hygiene only, and this proposal
  does **not** recommend spending a resident restart on it
  by itself; it becomes free if it ever rides along with a
  future flip Volmarr orders for another reason.
- If ordered: the installed binary's sha256 must be pinned
  at execution time and rehearsed per REDEPLOY_RUNBOOK.md
  §1's STOP rule (a sha that differs from the rehearsed pin
  stops the flip). The F16-177 reference build
  (sha256 `b8db25f8…` above) is the natural candidate, but
  it has not been soak- or rehearsal-run as a resident
  binary, and this proposal does not pre-pin it.

### P2 — Change B: the default-rung decision (Volmarr's alone)

Make the housetuned **E4B F16 rung** the resident's default
model, per REDEPLOY_RUNBOOK.md §5. This is a served-model
change (default moves from Gemma 4 26B-A4B Q8_0 to the
housetuned E4B F16 file), **not** a quantization tweak, and
it was deliberately not executed at F16-045R (the
2026-12-10 word covered the binary flip only).

- Rung file pin (runbook §1):
  `gemma4-e4b-heretic-housetuned.F16.gguf`, sha256
  `b1945ca2bf4b1855059ddf761e435379b165463edc0028d529674132e18bf8f3`.
- **No speed gain is claimed for P2.** The honest evidence:
  the E4B F16 rung loads and generates on the final tree —
  the PLE gate that blocked it at baseline is gone
  (FINAL_TABLE.md §6; independently reproduced by F16-177)
  — and ITEM11_ANSWER.md measured the rung FAITHFUL at
  20.11 t/s (d0) / 18.24 t/s (d24576) on its F16-028-era
  build. Those are bench numbers on a different harness
  from the resident's 26B serve figures; this proposal
  quotes no cross-harness ratio. P2 is a model-choice
  decision (which model the house default should be), not
  a speed decision.
- P2 was **not rehearsed** in F16-042 (runbook §5 says so
  plainly); if ordered, it gets its own §6.3 verification
  and the T7 rollback trigger (§6 below).

## 4. Expected gains — what the resident already has

Because the resident runs the final tree, the campaign's
audited gains are **already in force** for resident users
since the 2026-12-10 F16-045R flip. All figures below are
taken only from FINAL_TABLE.md (audited claim-by-claim at
F16-178: 206 numeric claims, 166 traced to surviving run
logs, 40 traced to their named records, **0 untraced**):

- **Deep-depth decode transformed** (FINAL_TABLE §2a,
  vs F16-012 baseline): Zen quant rungs at d8192 go
  9.7–10.0 → **37.7–44.6 t/s (≈3.8–4.5×)**; at d24576,
  3.7 → **25.0–27.6 t/s (≈6.8–7.4×)**; F32 at d24576
  3.34 → 15.39 t/s (4.6×). Shallow depth is flat
  (d0 quant rungs 52–56 → 51–54 t/s; IQ1_S +2.6%).
- **Ministral d24576 TIMEOUT closed** (FINAL_TABLE §2b):
  a cell that exceeded the 900 s harness cap at baseline
  now measures **10.50 t/s** median.
- **Llama-family long prefill** (FINAL_TABLE §3):
  SmolLM2 IQ2_M pp8192 63.23 → 111.28 t/s (**+76%**);
  Ministral pp8192 50.89 → 84.38 t/s (**+66%**). Zen
  prefill flat within ±2% at every cell.
- **PLE gate gone** (FINAL_TABLE §6): all three housetuned
  E4B rungs load + generate on the final tree; at
  baseline they were LOAD-BLOCKED outright.
- **TTFT** (FINAL_TABLE §7, carried from F16-170/166):
  no length slower vs baseline-implied TTFT (−37.5% to
  −61.5% at the four matched lengths); prefix-cache
  repeat of a 2,476-token prompt: **936.0 ms cold →
  2.3 ms warm**, byte-identical responses.
- **MTP speculation on the resident-class 26B stack**
  (FINAL_TABLE §8): prose **+38.8%**, code **+140.0%**,
  long **+145.7%** decode vs autoregressive; pooled
  acceptance 78.5%. The resident already serves with MTP
  engaged (F16-045R battery: draft/accepted > 0 on every
  row; clean-rerun serve speeds 56.25 / 99.12 / 93.54 t/s
  on the fixed set).
- Resident-facing confirmation at the flip itself
  (F16-045R_RECORD.md): the fixed prompt set came back
  **byte-identical across the flip** (prose `d7fe3792…`,
  code `3390f085…`, long `b1edd48d…` — the §6.2 expected
  values, on both the old and new builds).

**Expected gains from executing P1: zero (provenance
only). Expected gains from executing P2: none claimed
(model choice, §3).** Any future engine-code slice that
lands on main after d63d1622 would reopen this proposal's
delta section; none exists today.

## 5. Risks and open remainders bearing on the decision

From REGISTRY.md (F16-181), citing registry ids:

- **REG-001 — F16-172 vision gate FAIL (OPEN, bears
  directly on the resident).** The standing vision door's
  red case answers `Red` where the F16-097 baseline
  answers `OK: Red` — a first-token divergence, photo case
  PASS byte-identical. The flip window is
  `fe71fccb..ac806793`, i.e. **the resident's current
  build is inside the suspect window**, and F16-045R's
  own verification recorded the resident's vision door
  answering "Red". The bisect is owed and unrun; healing
  is Phase 12 work. Neither P1 (same code) nor P2
  (different default model, vision profile for the 26B
  unchanged) fixes this. Volmarr should decide P1/P2
  knowing the resident's vision door stands in this
  state today.
- **REG-016 — F16-045R rollback window closes
  2026-12-13 22:03 EST (TIME-BOUND, sequencing-critical).**
  Until that moment, removing drop-in 60-f16-045r.conf
  returns the resident to `gufo-fixed-aa84aa2e`. After it,
  that one-step rollback path is closed by the window's
  own terms. Any new flip ordered after 2026-12-13 22:03
  EST stands on its own backup + window (§7), not on the
  F16-045R one.
- **REG-002 — F16-139-D1 q8_0 KV decode defect →
  Phase 12 F16-187.** The q8_0 KV cache path diverges
  from the first graded token; q8_0 KV therefore stays
  **opt-in** and F16 KV stays the default. The resident's
  current config does not enable q8_0 KV (verified §1),
  so the resident is not exposed through its standing
  config; P1/P2 do not change this either way.
- **REG-003 — Gemma 26B-A4B Q8_0 word-1 collapse →
  Phase 12 F16-188.** A single-word loop defect filed
  against the 26B-A4B Q8_0 fixture class — the resident's
  default model class. It was **not** observed in the
  resident's fixed-set verification (all rows
  byte-identical at F16-045R and in the rehearsal), and
  whether it shares REG-002's root is not established.
  Filed here because it names the resident's served
  model; it argues for Phase 12 healing, not against
  P1/P2.
- **REG-013 — Graph decode ships opt-in, default OFF.**
  The F16-054 graph path measured −5.2%/−6.3%
  autoregressive, so it stays behind `GUFO_GRAPH_DECODE=1`.
  The resident's verified environment does not set it.
  No change proposed.
- **REG-005 — Lost bench trees.** The pre-Phase-10 bench
  log trees are gone from purpleraider; 40 of FINAL_TABLE's
  206 claims trace to their named records rather than
  surviving logs (F16-178). Re-measurement, not recovery,
  is the only road back. This caps the audit depth of §4's
  figures at exactly what F16-178 states — no figure in
  this proposal exceeds that provenance.

## 6. Updated runbook steps (if Volmarr orders execution)

REDEPLOY_RUNBOOK.md (F16-043) remains the operating book;
the following updates apply, each noted against its
section. The book itself is **not** edited by this slice.

- **§1 pinned facts — superseded pins.** Supervisor pid
  3666125 → **3207193** (and it will change again at any
  restart — expected, §4 of the book). "Current engine
  binary" `gufo-wired-4938016` → **`gufo-main-ac806793`,
  sha256 `0eefc889…`** (§1 above). The "crossed binary"
  pin `c839c400…` is **spent** (that flip already
  happened, twice over); any future flip pins its
  candidate at execution time under §1's STOP rule.
- **§3 pre-checks — unchanged, all must pass**, with the
  F16-045R precedent added: take the §3 backup first
  (F16-045R's was `backup-f16-045r-20261210-213150`,
  hash-verified before the flip), check MemAvailable
  (resident-idle ≈115 GiB at this slice's check), and
  reconcile the in-force binary from the supervisor's
  environment + drop-in read-back, not from records.
- **§4 Change A mechanism — as proven at F16-045R:**
  install the battery-proven binary under
  `~/.local/lib/gufo-resident/` by the house pattern, add
  a new numbered drop-in setting `GUFO_BIN`, daemon-reload,
  restart, record the new supervisor pid. F16-045R
  executed this end-to-end with the full §6 battery
  passing and no T-trigger firing.
- **§5 Change B — unchanged and unexecuted**; P2 above is
  exactly this section. Its symlink-into-models-dir step
  references (never moves) the vault rung file.
- **§6 verification battery — unchanged**, with one
  recorded caveat: trigger **T6** as written expects the
  vision request to answer "Red" — the current resident
  does answer "Red", so T6 passes literally, while the
  F16-097 baseline expects `OK: Red` (REG-001). Whoever
  runs a future battery must record the vision row
  against **both** expectations and not let the literal
  T6 pass bury the REG-001 state.
- **§7 rollback triggers T1–T9 — unchanged.**
- **§8 window — per-flip:** any new flip opens its own
  window (72 h after the flip or Volmarr's explicit
  close, whichever is later). The **F16-045R window is
  separately still open until 2026-12-13 22:03 EST**
  (REG-016); a flip executed inside it must state which
  window governs which change in its record.

## 7. Rollback plan

- **P1 rollback** (if ever executed): remove the new
  drop-in → daemon-reload → restart → resident returns
  to `gufo-main-ac806793` (sha256 `0eefc889…`, on disk,
  untouched). Verify per runbook §7.2 step 4 (fixed set
  byte-identical to §6.2 values, vision row recorded per
  the §6 caveat above). Until **2026-12-13 22:03 EST**
  one further step exists: removing drop-in
  60-f16-045r.conf returns to `gufo-fixed-aa84aa2e`
  (REG-016); after that date that step is closed.
- **P2 rollback** (runbook §7.3, independent of P1):
  remove the default-rung drop-in → daemon-reload →
  restart → default requests resolve to
  `gemma-4-26B-A4B-it-heretic.Q8_0` again; `/api/tags`
  unchanged. The models-dir symlink may stay or be
  removed (record which); the vault original is never
  touched either way.
- **No binary is ever deleted in a rollback** (runbook
  §7.2 step 5). The §3 backup of supervisor + config is
  the restore source if a rolled-back resident does not
  reproduce its expected fixed-set bytes — that case
  escalates to Volmarr immediately (runbook §7.2 step 4).

## 8. Decision asked

Volmarr's word, either, both, or neither:

- **P1** — provenance install of a d63d1622 build
  (zero expected gain; not recommended on its own).
- **P2** — Change B: E4B F16 becomes the resident
  default model (model choice; no speed gain claimed).

Until that word: **nothing is executed, nothing is
prepared on the machine, and the resident keeps serving
`gufo-main-ac806793` exactly as verified in §1.**
