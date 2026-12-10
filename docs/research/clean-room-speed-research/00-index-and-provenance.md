# Clean-Room Speed Research — Index and Provenance

This document set is the Ugla volume of the Clean-Room Speed Research Campaign:
a study of three independent inference engines — **NInfer**, **Strata**, and
**vLLM** — undertaken to learn, in our own words and from primary source
evidence, how fast inference is actually achieved, and to map every significant
technique onto Ugla's own subsystems so the lessons can be adopted deliberately
rather than by imitation. Nothing in this set is copied code. Every mechanism is
described in original prose, with the source file and symbol that evidences it
named beside the description, so any reader can verify a claim against the
studied tree in minutes. Where a claim rests on a project's own documentation
rather than on code we read, the text says so explicitly.

## The volume map

| File | Contents |
|---|---|
| `00-index-and-provenance.md` | This file: provenance, method, licenses, the Ugla base head, and how to read the set. |
| `01-ninfer-deep-dive.md` | NInfer end to end: the lane-scheduled native C++/CUDA engine, its shape-specialised operator system, the context pool, QSA and KPool-MLA sparse attention, GDN/KDA hybrid state with replay folding, the slotted expert cache, and the fitted speculative cost model. |
| `02-strata-deep-dive.md` | Strata end to end: the tiered-MoE memory-hierarchy engine, all six backends including Metal, QSA/GDN/MLA hybrid attention, quantised KV (INT8, Q4-Hadamard, K8V4, FP8), the profile-driven adaptive expert cache, verify-window decode, and prefill streaming. |
| `03-vllm-deep-dive.md` | vLLM end to end: the three-process V1 architecture, PagedAttention, the token-budget scheduler, the attention-backend registry, torch.compile and CUDA graphs, fused MoE, parallelism, and the loader/transfer stack. |
| `04-attention-kernels.md` | Attention compared mechanism by mechanism: fused append-and-attend, online softmax, split-K and merge, grouped-query tile reuse, QSA block selection and block-union, MLA latent compression, paged and FlashAttention-family backends, sliding windows, and the cost accounting that decides between them. |
| `05-kv-cache-and-memory-management.md` | KV and continuation state: paged blocks, prefix caching by exact identity and by chained hash, quantised KV formats, cyclic/ring caches, host streaming tiers, elastic VMM growth, hybrid and recurrent state, conversation checkpoints, and preemption by restore versus replay. |
| `06-quantization-paths.md` | Quantisation: weight formats and layouts, codebooks, fused dequantisation, activation quantisation, KV quantisation, FP8/NVFP4/NF4/microscaling schemes, per-matrix and per-tensor scheme selection, calibration as a conversion-time act, and load-time repacking. |
| `07-scheduling-and-continuous-batching.md` | Scheduling: lane membership, token budgets, continuous batching, chunked prefill, prefill/decode interference control, async scheduling, preemption policies, batch slots and batch groups, verify windows as a batching form, and the single-user counter-argument. |
| `08-speculative-decoding.md` | Speculative decoding: MTP heads, DFlash and DFlash2 block drafters, DSpark, EAGLE, draft-model speculation, n-gram and suffix lookup, tree verification, rejection sampling, adaptive draft length, and NInfer's fitted, online-updated cost model. |
| `09-graph-capture-and-operator-fusion.md` | Graph capture and fusion: CUDA graphs with node-parameter patching, child graphs and switchable sections, Programmatic Dependent Launch, HIP graph analogues, torch.compile passes and piecewise capture, fused epilogues, Metal command-buffer discipline, and graph shape bucketing. |
| `10-weight-loading-and-io.md` | Weight loading and I/O: the `.ninfer` artifact, the `.strata` container, GGUF, safetensors and mmap, pread and io_uring registered reads, lazy readers, load-time materialisation and repacking, sharding during load, pinned transfer discipline, and the SSD-resident PLE/engram tables. |
| `11-allocator-design.md` | Allocator design: generational record-class pools, bump arenas with scoped rewind, block pools with reference counts and LRU eviction, VMM elastic growth, pinned staging rings, persistent workspaces grown to a high-water mark, fragmentation policy, and startup memory planning. |
| `12-adoption-ledger-ugla.md` | The adoption ledger: every significant technique mapped onto named Ugla subsystems and files, with expected gain (marked as estimate), risk, effort, and a recommended order — plus an honest do-not-adopt section for techniques that fit Strix-class HIP poorly. |

## Sources studied

Three source trees were cloned onto the study machine (purpleraider) under
`~/src/cleanroom-study/` and read read-only. No engine was built or run for
this study; every claim is a reading claim, and the evidence index of each
research crew's corpus names the file and symbol behind it.

### NInfer

- **Upstream:** NInfer, a standalone original project by Neroued — not a fork
  of vLLM, llama.cpp, TensorRT-LLM, or SGLang. Clone URL as given in its
  README: `https://github.com/Neroued/ninfer.git`. The CMake project is
  `project(ninfer LANGUAGES C CXX CUDA)`; third-party code is confined to
  `third_party/`; the operator tree under `src/ops/` is organised around
  NInfer's own contracts in `include/ninfer/ops/*.h`.
- **Commit studied:** `dc60e8e94c3562386389b3ded024223e7000ffd1` (branch
  `master`), subject "chore(qwen4): update model card manifest and hash for
  1207 MTP weights", verified with `git log -1 --format=%H` before study.
- **License:** Apache License, Version 2.0, read directly from the `LICENSE`
  file at the repository root.
- **Targets:** GeForce RTX 5090 (`sm_120a`, x86-64) and DGX Spark / GB10
  (`sm_121a`, AArch64). No AMD, generic-CUDA, or CPU-transformer path exists.

### Strata

- **Upstream:** Strata by Niko1221 and contributors —
  `https://github.com/Niko1221/Strata`, with a Hugging Face organisation
  `strata-engine`. Strata is its own engine, server, desktop app, and file
  formats; it *vendors* parts of llama.cpp/ggml (under `engine/third_party/`)
  and acknowledges a community fork lineage (Unsloth support "follows
  eddoursul/Strata", per `docs/HOW_IT_WORKS.md`). The fork held for study was
  `RuneForgeAI-Strata-Hack`.
- **Commit studied:** `7db50583baa0cb355bcb156cd51651260c771546` (branch
  `main`), subject "Merge int/next-mactest: Metal prompt_workspace_growth
  fixture follows the architecture work's PromptBufs and pc_setup (test
  only)", verified before study.
- **License:** MIT License, `LICENSE` at the repository root, "Copyright (c)
  2026 Niko1221 and the Strata contributors". Third-party pieces keep their
  own licences, catalogued in `notices/` and in `docs/HOW_IT_WORKS.md`:
  the vendored ggml parts (MIT), the web font (SIL OFL 1.1), a
  speed-projection vector (Qwen Community License 1.0), DFlash2 drafter
  kernels by tjm8874/Jesús Gulfo (MIT, `notices/DFLASH2-TJM8874-MIT.txt`),
  Inkling-2-Mini-DFlash2 drafter weights (Apache-2.0, Inco AI / z-lab), and
  Qwen4 tokenizer test fixtures (Apache-2.0, Qwen/Alibaba). Model weights are
  never in the repository; each model's own licence applies to it.

### vLLM

- **Upstream:** vLLM, the open-source LLM inference and serving library
  originally developed in the Sky Computing Lab at UC Berkeley; the tree's
  README links the PagedAttention paper (arXiv 2309.06180). The fork held for
  study was `RuneForgeAI-vllm-Hack`
  (`https://github.com/hrabanazviking/RuneForgeAI-vllm-Hack.git`); at the
  studied head the tree is essentially upstream vLLM `main` carried in the
  fork, and this set documents the tree as found without asserting
  fork-specific divergence that was not diffed.
- **Commit studied:** `974bded893a932e06b62e25f64b61b079d642c52` (branch
  `main`), verified with `git log -1 --format=%H` before study.
- **License:** Apache License, Version 2.0, read directly from the top-level
  `LICENSE` file; source files carry `SPDX-License-Identifier: Apache-2.0`.
- **Shape:** Python ≥3.11,<3.15 (`pyproject.toml`, package `vllm`), a large
  native extension tree in `csrc/` (CUDA/HIP C++), a `rust/` component, and
  CMake driving the native build; 200+ model architectures per its README.

## The Ugla base

- **Repository:** RuneForgeAI-Ugla — Ugla, a C++20/HIP local inference engine
  for AMD Strix-class machines (proof machine: Strix Halo, gfx1151), forked
  from Gufo, GGUF-based, with `extensions/gemma4/` folded in.
- **Base head this set was written and banked against:**
  `98097c7c605b0b6148cfdf7fded519ed42e6f689` on `main` of the house remote
  `fork` ("Merge yrsa/f16-143-numerics-verdict into main (F16-144 Phase 8
  close-out integration)"), verified by `git fetch fork` and
  `git log -1 fork/main` before the writing worktree was created. The set was
  authored on branch `yrsa/cleanroom-speed-research` in its own worktree and
  merged to `main` on completion; the final merged head is recorded in the
  campaign report that accompanies this set, and every Ugla file named in
  Volume 12 was checked against the tree at the base head above.
- **Placement:** `docs/research/clean-room-speed-research/` inside the repo.
  The repo's public documentation lives under `docs/`, developer design
  records under `docs/internal/`, and imported research collections under
  `research/`; this set is a research study written *for* the Ugla project
  rather than an imported external collection, so it sits as a named research
  directory under `docs/`, beside the internal design records it is meant to
  feed. The set carries its own index (this file); no existing README was
  modified to accommodate it.

## Clean-room method statement

1. **Read-only study.** The three crews that produced the source corpus read
   the trees with grep, directory listings, and file reads only. No source
   engine was built, run, profiled, or patched. Performance figures quoted in
   this set are the projects' own published figures, attributed as such, or
   arithmetic derived from stated byte counts — never measurements of our own.
2. **Own words.** Every mechanism is redescribed from its evidence, not
   paraphrased line by line from comments or documentation. Short symbol
   names, file paths, and numeric constants are cited as evidence; no code
   body, kernel, or substantial comment text is reproduced. Where a source
   header states a design rule in a sentence we could not improve, we
   summarise the rule and cite the header.
3. **Evidence discipline.** A technique appears in this set only if a corpus
   file names the file and symbol that implements it. Absences were checked,
   not assumed: each deep dive closes with what was looked for and not found
   (for example, NInfer has no mmap weight loading and no n-gram drafting;
   vLLM at this head has no fastsafetensors loader class; Strata has no
   Vulkan/OpenCL backend and no torch.compile/Triton in its engine build).
4. **Deepening.** Where the corpus sampled a mechanism at contract level, the
   writing pass returned to the trees for the surrounding structure —
   directory taxonomy, neighbouring policy headers, commit subjects at HEAD —
   before writing the volume that depends on it. Kernel internals are
   described at the level the evidence supports; this set does not claim
   line-by-line kernel readings that were not performed.
5. **Adoption is a proposal, not a port.** Volume 12 maps techniques onto
   Ugla's real subsystems as engineering proposals with estimated gains. No
   code from any studied repository is carried into Ugla by this set, and
   nothing here licenses copying: NInfer and vLLM are Apache-2.0 and Strata
   is MIT, but the campaign's rule is stricter than the licences — ideas and
   mechanisms, reimplemented; code, never transcribed.

## How to read the set

Read the three deep dives (Volumes 01–03) for the engines as wholes: each is
written to stand alone, with its own architecture map, request lifecycle, and
an account of where its speed comes from. Read the cross-cutting volumes
(04–11) when you care about one technique family across all three engines —
they are comparative by construction and assume you have at least skimmed the
deep dive of whichever engine you care about most. Read Volume 12 last and
first: last, because its judgements depend on the evidence in the other
volumes; first, if you are planning Ugla work, because its ordering is the
campaign's actual recommendation and the other volumes are its footnotes.

A note on vocabulary. The three engines name similar ideas differently —
*lanes* (NInfer), *slots* and *windows* (Strata), *sequences* and *steps*
(vLLM) — and this set keeps each engine's own word inside its own volume,
resolving the synonyms explicitly in the cross-cutting volumes rather than
imposing one dialect on all three. "Estimate" always means our reasoned
expectation, never a measurement; the word is repeated at every estimate in
Volume 12 so no number can be misread as a benchmark result.
