# ROLLBACK — Ugla code-tree rollback procedure (F16-163)

**What this book does:** returns a serving instance from the
campaign's current integrated tree to the **campaign-start tree**
in one procedure, and proves the rolled-back instance serves
byte-identically to the start tree's own reference outputs.
Rehearsed end-to-end on a side instance in F16-163
(2026-12-10; record `F16-163_RECORD.md` in the campaign folder;
evidence `~/src/gufo-f16-bench/rollback163/` on purpleraider).

## 1. The two trees, in repo terms

| Tree | Commit | Evidence |
|---|---|---|
| Campaign-start tree | `1266de51b99779c2f704b1b94837a34a268aa0e8` | The campaign build base seated 2026-12-01 (Step A integration head on `yrsa/our-gufo`). In this repo's history it is a **direct ancestor** of the current tree: `git merge-base --is-ancestor 1266de51 484d97ea` = true, verified live at rehearsal time; the current tree is 559 commits ahead of it. |
| Current integrated tree | `484d97ea5b45e6a3b7199db4bdac1e209d24f794` | Ugla `main` head, ls-remote verified at rehearsal time. |

Because the start tree is an ancestor, the rollback is a plain
backward move along one history — no cherry-picking, no history
rewrite, no force-push, ever.

## 2. Discipline (mirrors the F16-045 redeploy discipline)

- **Stage alongside, never overwrite.** Both binaries are copied
  (never moved) into a rollback kit directory and pinned in a
  `SHA256SUMS` manifest that is verified (`sha256sum -c`, every
  line OK) **before** the rehearsal and **again at swap time**.
  A hash mismatch at any point = STOP.
- **The resident is never the rehearsal subject.** All work runs
  on a side instance (the campaign's `:187xx` family). Applying
  this procedure to the resident is a separate, gated act under
  the REDEPLOY_RUNBOOK (F16-043) discipline and Volmarr's word.
- **One heavy GPU job at a time** under the GPU flock
  (`~/src/.gufo-sr-gpu.lock`); check MemAvailable before the run.
- The transient Ollama on `:11437` is never touched.

## 3. The procedure (one procedure, five steps)

Preparation (not timed; do it before any rollback is needed):

0. **Stage the kit.** Build (or take the verified build of) each
   tree, copy the two binaries alongside each other into the kit
   dir under distinct names (`gufo-start-<short>`,
   `gufo-current-<short>`), write `SHA256SUMS`, verify it.

The rollback itself (timed; the F16-163 bound is §5):

1. **Stop** the side serve running the current tree; confirm the
   port is free.
2. **Verify the kit manifest** (`sha256sum -c SHA256SUMS` in the
   kit dir; rc must be 0).
3. **Swap** the instance's active binary pointer to the staged
   start-tree binary (the rehearsal used an `active-gufo`
   symlink; a supervisor config pointing at the staged binary is
   the same act). The current binary stays on disk, untouched —
   rolling forward again is re-pointing, not rebuilding.
4. **Serve** the rolled-back binary on the same side port with
   the same serve arguments and the same model; wait for
   readiness (`GET /v1/models` → 200).
5. **Verify**: re-run the fixed probe set (§4) and compare every
   output byte-for-byte against the start tree's reference
   outputs. Any mismatch = the rollback has NOT completed;
   record it and stop.

## 4. The probe set (fixed, greedy)

Model: `SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf`,
sha256 `71b43b8bdfa92496df78834484393ade3199d8ec0c74a38849a593a27cddad9d`
(a core-native llama-family fixture both trees serve; the
gemma4 E4B rungs cannot be the common probe — the start tree
predates PLE support, which is what the campaign built).
Endpoint `POST /v1/completions`, `temperature 0`, `seed 42`,
`max_tokens 96`, `ignore_eos true`, `cache_prompt false`.
Prompts (verbatim): prose — "The old lighthouse keeper climbed
the stairs at dawn, carrying"; code — "def fibonacci(n):\n
# return the nth fibonacci number\n"; fact — "The capital of
France is Paris. The capital of Germany is".

Reference outputs are captured from the start tree itself
(leg A of the rehearsal), never assumed.

## 5. The bound and the F16-163 rehearsal result

- **Filed bound (before the run): 300 s** for steps 1–5 complete.
  Basis: side-instance cold start ~8 s (F16-155), a 1.7 B model
  load, and 3×96-token probes at ~100 tok/s — the bound is more
  than 10× the expected wall.
- **Measured: 5.9 s total** (stop 0.2 s, manifest verify + swap
  0.4 s, serve ready 2.0 s, probe set ~3.3 s) — inside the bound
  with 98% headroom.
- **Byte identity: PASS.** All three rolled-back outputs are
  `cmp`-identical to the start tree's reference outputs
  (prose `42480a7b…`, code `f07634b3…`, fact `e4e69426…`).
  Observation, not a gate: on this probe set the current tree's
  outputs were also byte-identical to the start tree's.

*Book filed by the F16-163 slice, 2026-12-10. Sources:
CAMPAIGN_STATE.md (build base + main head), REDEPLOY_RUNBOOK.md
(F16-043 discipline), F16-155_RECORD.md (side-instance cold
start), and the live rehearsal evidence cited above. The
resident supervisor (pid 3453405) was verified alive and
untouched before and after the rehearsal.*
