# W18 Amendments — MC9 M5 acceptance-sweep staging

Worker: W18 (MC9 crew). Date: 2026-12-19. Scope: LIGHT staging only — no engine runs, no builds, no GPU work, no repo pushes. Resident supervisor never touched.

Source of requirement: W7_DOWNRAMP_NOTES.md §6 "Required harness changes for W8 (sequence constraints)":
- Item 1: DOWN_SETTLE_SECONDS 20 -> >=45 (per-dwell minimum in sequence.json; per-transition, not per-phase). Needed so E3 POST_EXIT_CONTINUATION_S (30 s alive after exit) is covered by the remainder of the dwell.
- Item 2: IDLE_SECONDS 60 -> >=120, structured as settle 30 / window 60 / alive-tail 30, then the short probe. Needed for §7.2 TRIM_SETTLE_S 30 + §7.3 POST_TRIM_WINDOW_S 60 + 30 s run-alive tail.

## Changes made

| File | Key | Old | New |
|---|---|---|---|
| m5-sweep.sh (line 85, shell default `${DOWN_SETTLE_SECONDS:-20}`) | DOWN_SETTLE_SECONDS default | 20 | 45 |
| m5-sweep.sh (line 86, shell default `${IDLE_SECONDS:-60}`) | IDLE_SECONDS default | 60 | 120 |

No other location defines these defaults: grep of sweep.env, check_config.py, W8/W16 notes found no DOWN_SETTLE_SECONDS / IDLE_SECONDS defaults in sweep.env (sweep.env carries TRIM_SETTLE_S=30 only, a distinct spec parameter, left unchanged). The harness defaults live solely in m5-sweep.sh, so both amendments were applied there, preserving the files' existing `${VAR:-default}` style. sweep.env was not modified.

W7 §6 items 3-5 (consume fixtures/sequence.json step list with interleaves/timeouts/FAILED_TO_DESCEND marking; UP steady enforcement UP-1; manifest additions per DOWN step) are harness-behaviour changes, NOT value amendments — they are recorded as open items in MC9_DEFECT_REGISTER.md / run book, not implemented by W18 (light staging scope).

## Verification (from disk, 2026-12-19)

- `bash -n m5-sweep.sh` — OK.
- `python3 check_config.py sweep.env` — exit 0: "sweep.env OK: 76 keys, 76 required, no duplicates" (note: EVICT_SAMPLER is UNSET placeholder, preflight must resolve it).
- `./m5-sweep.sh --dry-plan` — exit 0, plan prints in full; DOWN steps now read "45s settle" and IDLE steps read "120s no load" for all four depths (32768, 131072, 262144, 524288). Note W14 D1: --dry-plan runs NO gate; exit 0 is not readiness (see defect register).
