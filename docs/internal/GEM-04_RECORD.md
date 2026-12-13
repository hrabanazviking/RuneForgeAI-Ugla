# GEM-04 — REG-005 evidence re-measurement — RECORD

**Worker:** GEM-04 crew (GEMMA4 road, F16 remainder registry
completion). **Date:** 2026-12-13 EST. **Venue:** purpleraider
(homelink-775910) — GPU re-measurement under the house flock;
VM (this record + the FINAL_TABLE §5 correction).
**Tree measured:** Ugla fork main @
`cac865dfd6f583ea0d1c762dc647a52331aaf734` (ls-remote verified
this session; worktree `~/src/gufo-f16-integrate-main`).
**Binary:** `~/src/gufo-f16-integrate-main/build-gpu/gufo`,
sha256 `f57793f27493b1fdcfc306767c9809101ebe610bbc133a01534e3fab2ef4998e`
— the build the F16-172 merged-main battery already proved on
this exact tree (vision172/battery_state.txt).
**Bench tree (banked with the campaign evidence on device):**
`~/src/gufo-f16-bench/gem04/` — `run_gem04.py`, `run_all.sh`,
`driver.log`, `state.txt`, `results.json`, `logs/` ×9,
`greedy/` ×9 (+ `.stdout.txt` sidecars), `generation_compare.json`,
`stderr_diff_summary.json`.

## 1. Protocol recovered (from the records, not invented)

F16-012's greedy leg (BASELINE_TABLE.md §7) and F16-174's
(final174/run_final.py, read from disk this session) agree:
`gufo prompt -m <fixture> -p "The capital of France is" --raw
-t 0 -s 42 -n 128` (final174 adds `--no-display-prompt`), one
file per loadable fixture, the file holding the invocation's
full merged `stdout + "\n[stderr]\n" + stderr` exactly as
run_final.py's `run()` writes it. GEM-04's runner replicates
that code path verbatim, changing only the binary (current
tree) and the output tree. The 9 fixtures and their on-disk
paths are run_final.py's `ALL` set (6 Zen rungs incl. the F32
oracle at `~/src/t3-fixtures/refs/zen.F32ref.gguf`, SmolLM2
IQ2_M + IQ1_S, Ministral-3-3B Q4_K_M — paths in results.json's
runner source, fixture pins per FIXTURES.md).

Session rails: whole session under `flock -x
~/src/.gufo-sr-gpu.lock` (run_all.sh); MemAvailable
120,015,104 kB before / 120,156,340 kB after; resident
supervisor pid **3207193** verified alive before and after
(state.txt), never touched; transient Ollama :11437 never
touched; machine up 28 days (not just-booted). All 9 runs
rc=0 (driver.log walls 0.7–22.8 s).

## 2. The executed diff — per-fixture verdicts

Full merged-file sha256 (the F16-012/F16-174 protocol value),
re-hashed from the banked files:

| Fixture | GEM-04 sha256 (cac865df) | vs BASELINE_TABLE §7 (F16-012) | vs FINAL_TABLE §9 final174 (ac806793) | Generation text vs final174 |
|---|---|---|---|---|
| Zen IQ1_S | `1af74f167fb8b3297b00ce8974c026d0cd30f6a5d096800feee9eed0e3d13a89` | DIFFERS (`ec72afb0…`) | DIFFERS (`213575b0…`) | **IDENTICAL** |
| Zen IQ2_S (file) | `0c3656935a203e57df4747bd8649d6989d7e48dcbd256dd60e2c17110f3d168f` | DIFFERS (`174e5b34…`) | DIFFERS (`de9a1552…`) | **IDENTICAL** |
| Zen IQ2_XS | `547b8d21e322a3fe11a5f699712b3fec82929a2b46b5f65aad84d2d9a5db1114` | DIFFERS (`7e850455…`) | DIFFERS (`76f25a45…`) | **IDENTICAL** |
| Zen IQ2_M (file) | `5de00bb9417193869f64dcdf1bf4e1ce4ee5e57b6a7301157deaebde0307005a` | DIFFERS (`4f846327…`) | DIFFERS (`97a5f43e…`) | **IDENTICAL** |
| Zen IQ3_XXS | `00589a501872d8f760350515abb393c2f72b12487d6f4d5c4559800e5184dbad` | DIFFERS (`27bef3a6…`) | DIFFERS (`237d2abe…`) | **IDENTICAL** |
| Zen F32 | `dddb73e123965ee48c8e6e34522535c3dcb99f766d7a7f53e2b7ba071b142f3f` | DIFFERS (`22a8e33f…`) | DIFFERS (`43ecc89b…`) | **IDENTICAL** |
| SmolLM2 IQ2_M | `a8ef5b3b28f9e2df90c358969a269718d9d8fea9243649f5cc1c7c4a84636160` | DIFFERS (`e02d3f81…`) | DIFFERS (`0773870f…`) | **IDENTICAL** |
| SmolLM2 IQ1_S | `8def0e29403531bbb3b9bdfdd1152fb24c446bd111ccd49fdff0835a14a8fbbe` | DIFFERS (`055733ac…`) | DIFFERS (`1fb0be13…`) | **IDENTICAL** |
| Ministral Q4_K_M | `b802d46831b8f3561ac233b88087b6ee94424f3fcd2196404df2955224328b4d` | DIFFERS (`b9e8f6ff…`) | DIFFERS (`1eed9fe7…`) | **IDENTICAL** |

(Full §7 / §9 values: BASELINE_TABLE.md §7 and FINAL_TABLE.md
§9 respectively; final174's on-disk files were re-hashed this
session and match §9 exactly, 9/9 — the same check F16-178 ran.)

### Why every full-file sha differs — the file-level finding

The prescribed file-level diff **was executed** this slice —
against final174, whose archive survives. Result, per fixture
(diff scripts' output banked as `generation_compare.json` +
`stderr_diff_summary.json` in the bench tree):

- **Generation text is byte-identical on all 9 fixtures**
  between ac806793 (final174) and cac865df (GEM-04). The
  generation-only sha256s (timing lines stripped; table in
  `generation_compare.json`) match pairwise 9/9 — e.g. Zen
  IQ1_S `d087059e…`, Ministral `fa764640…`.
- **Every byte that differs sits in a timing line.** Zen
  (qwen3 driver): the merged files differ in exactly **1 of
  111 stderr lines** — `Model loaded in NNN ms (success).`
  (e.g. IQ1_S 470 ms vs 359 ms; F32 2870 ms vs 893 ms); the
  dispatch-telemetry lines are byte-identical. Llama-driver
  fixtures: stderr is **byte-identical in full**; stdout
  differs only in its `[Model Load]: 0.0… s` head line and
  its trailing `Generated N tokens … pp X tok/s, tg Y tok/s`
  summary line (e.g. SmolLM2 IQ2_M tg 128.994 vs 109.073 t/s).
- Consequence, stated plainly: **the merged-file sha256 of
  this protocol is not a generation-fidelity measure** — it
  embeds per-run timing values, so two runs of the *same*
  binary on the *same* tree would also differ. The F16-012 →
  F16-174 sha divergence (all 9, FINAL_TABLE §9) therefore
  cannot, on its own, evidence any generation change; and
  the generation component that *can* be diffed today —
  final174 vs the current tree — is byte-identical 9/9.

### Verdict vs (a) BASELINE_TABLE §7

All 9 GEM-04 full-file sha256s DIFFER from §7's published
values — the same verdict F16-174 reached, now re-measured on
the current tree. The file-level generation verdict against
F16-012 itself **remains unexecutable**: the baseline archive
is gone, so §7's generation text cannot be recovered or
diffed. What the new evidence does establish is that a sha
difference of this file format is expected even with zero
generation change (timing lines), so §7-vs-today sha
divergence is **not evidence of a generation divergence** —
and equally not proof of identity. The honest per-fixture
verdict vs §7 is: *sha DIFFERS; generation-level verdict
unavailable (archive lost); the format's timing content
fully accounts for the class of difference.*

## 3. FINAL_TABLE §5 correction (REG-005 family, second leg)

FINAL_TABLE.md §5's sentence "The MemAvailable cross-check
remains inapplicable on this APU (HIP pool invisible to
MemAvailable)" was corrected **in place** in the VM campaign
copy (`~/workspace/your_files/gufo-f16-speed-robustness/FINAL_TABLE.md`):
a dated **[CORRECTION 2026-12-13, GEM-04 …]** block now stands
immediately beside the sentence, recording that
MEMORY_BASELINE.md's 2026-12-02 amendment reversed the
conclusion (proven loads DO register in MemAvailable —
Δ ≈ 10.8–10.9 GiB @ depth 4096, ≈ 13.7 GiB median @ 32000;
the delta method validates registration, not the weights+KV
totals; attribution remains REG-015). The superseded sentence
itself was **not removed or altered** — hand-edit only, per
the campaign's in-place correction pattern (cf. CLS-008's
STATE.md UPDATE block). No §5 number changes.
**In-repo copy check:** no `FINAL_TABLE*` file exists in any
Ugla worktree on purpleraider (`find ~/src -name
'FINAL_TABLE*'` empty; the sentence's text greps nowhere in
the repo trees) — the table lives only in the campaign
folder, so there was no second copy to correct. The in-repo
`docs/internal/CLAIM_AUDIT.md` carries the audit, not the
table.

## 4. Coverage of the 40 TRACED-WITH-NOTE claims — stated plainly

CLAIM_AUDIT.md §1 counts the 40 as: §1 roofline 6, §5 census
leg 5, §8 speculation 18, §9 baseline-side greedy 9, §10
null-rig 2.

- **Covered by this re-measurement: the 9 §9 baseline-side
  greedy claims — partially.** They are now re-measured on
  the current tree (new banked log tree: `gem04/`), and the
  executed file-level diff vs final174 is filed above. They
  are NOT converted to log-traced against F16-012: the
  original archive is unrecoverable, so the §9 claims' status
  improves from "sha-only comparison possible" to "sha
  re-measured on current tree + generation byte-identity
  proven for the final174→current leg + the sha-difference
  class explained (timing lines)". The coordinator decides
  how much of REG-005 that closes.
- **Still TRACED-WITH-NOTE, untouched by this slice (31):**
  §1 roofline (6 — the `raw/` stream_bench logs; no roofline
  re-run was in this slice's brief), §5's F16-009 census leg
  (5 — no census re-run), §8 speculation (18 — the `spec101/`
  tree; no speculation re-run), §10 null-rig (2 — the `rig/`
  tree; no rig re-run). Each closes only by its own
  re-measurement under its own protocol, per REG-005's
  re-open trigger.
- REG-005's other folded item — the §5 MemAvailable sentence
  correction — **is done** (§3 above).

## 5. Rails held

Resident supervisor pid 3207193 alive before/after, never
touched; transient Ollama :11437 untouched; GPU work only
under the flock, one job; MemAvailable ~120 GB throughout;
no engine code changed; no README touched; FINAL_TABLE.md
hand-edited by append-beside only, never overwritten;
REGISTRY.md and CAMPAIGN_STATE.md **not edited** (per brief —
the coordinator files closures); no file deleted; no Docker;
no services; no hardcoded IPs. No execution-risk flag fired
on any step of this slice.

## 6. Bank

- This record: campaign folder (VM), beside FINAL_TABLE.md.
- Bench tree: `~/src/gufo-f16-bench/gem04/` on purpleraider
  (complete file list in the tree; results.json carries every
  sha256 above with its source file path).
- Repo side: this record banked as
  `docs/internal/GEM-04_RECORD.md` on branch
  `yrsa/gem-04-remeasurement` from fork main cac865df —
  explicit-refspec push to `fork`, ls-remote verified
  (details in the banking addendum the crew files at close).

**GEM-04: COMPLETE — the 9-fixture greedy set re-measured on
cac865df; executed file-level diff vs final174 filed
(generation byte-identical 9/9; full-file sha differences
wholly in timing lines); §5 MemAvailable sentence corrected
in place; 9 of the 40 TRACED-WITH-NOTE claims re-measured
(partial, as stated), 31 remain traced-with-note.**
