# Documentation completeness — F16-184 sweep

Slice F16-184 of the Gufo F16 / Ugla campaign (Phase 11). Tree: Ugla
main @ `5e71d4aa61345ceb8444e5f8f4441b2580d85472`, branch
`yrsa/f16-184-docs-completeness`, machine purpleraider (ROG Flow Z13,
gfx1151). Full record: `F16-184_RECORD.md` in the campaign folder.

## The gate tool

The repository's real documentation checker is
`tools/ci/check-docs.py` (see [development](development.md)): it
verifies the required-documents list, every local Markdown link and
anchor, fenced-JSON syntax, and the public-page rules from
`docs/AGENTS.md`. Its unit test is `tests/tools/check_docs_test.py`
(13 tests, OK on this tree). The gemma4 extension has no separate
checker; the core checker walks the whole tree, extension included.

## Verdict

Before this slice, on pristine main, the checker FAILED with 10
errors. After the fixes below it is GREEN (822 files / 1251 links before this document itself was added; final run including it):

```
[check-docs] PASSED: 823 markdown files and 1252 local links/anchors verified with zero broken links or invalid JSON blocks.
```

Extension subset, measured separately with the checker's own
functions: 26 markdown files under `extensions/gemma4/`, 168 local
links checked, 0 errors.

## The 10 errors and their fixes

Eight broken links lived in the vendored MimirAlloc research tree
(`research/mimiralloc/`). Its PROVENANCE.md records that `src/`,
`include/`, `tests/` and the repo-root files of the source project
were deliberately not vendored, so links into them could never
resolve here. Each was repointed to the same path in the source
repository (`hrabanazviking/RuneForgeAI-MimirAlloc`, branch `main`;
every target verified HTTP 200 before the edit):

| File | Link | Fix |
|---|---|---|
| docs/ENGINEERING_GUIDE.md | `../README.md` | source-repo README |
| docs/POST_Z13_PRODUCTION_EXECUTION_ROADMAP_2026-11-13.md | `../README.md` | source-repo README |
| docs/POST_Z13_PRODUCTION_EXECUTION_ROADMAP_2026-11-13.md | `tests/perf/recorded_run_z13_z097.txt` | source-repo path |
| docs/PRODUCTION_AND_BEYOND_MASTER_ROADMAP_2026-11-07.md | `../tests/abi/recorded_run_m009.txt` | source-repo path |
| docs/PRODUCTION_AND_BEYOND_MASTER_ROADMAP_2026-11-07.md | `../include/mimir_alloc.h` | source-repo path |
| docs/PRODUCTION_AND_BEYOND_MASTER_ROADMAP_2026-11-07.md | `../SECURITY.md` | source-repo SECURITY |
| docs/field-notes/android-arm64-2026-11/10_MIMIRALLOC_REQUIREMENTS.md | `../../../LICENSE` | source-repo LICENSE |
| docs/PHASE_6_BOUNDARY_WIRING_F003.md | inline-code `external_call` example parsed as a link | reworded to "invoked with `(args...)`"; no content lost |

Two public pages were not listed in the docs index, as the
public-page rules require. `docs/README.md` was hand-edited (never
overwritten) to add, under "Run it well":

- `docs/speed-campaign-baseline-gemma4-26b.md`
- `docs/BIFROST_SECOND_BRAIN_INFERENCE_OFFLOAD_2026-11-19.md`

No other content was changed. Nothing was deleted.

## Roadmap-promise sweep

Every ALL-CAPS `.md` deliverable named in the campaign roadmap was
located on disk: in the campaign folder, in its `research/`
subfolder, or in this directory (`docs/internal/`). No promised doc
is missing. The campaign folder itself holds 242 markdown files and
contains no Markdown links at all (its docs cite each other by bare
filename), so it has zero broken links by construction; its slice
record census is in the slice record.
