# 10 — Weight Loading and I/O Across the Three Engines

Loading is the first performance a user ever sees, and the three engines
disagree about it more fundamentally than about any kernel: NInfer refuses
to memory-map its weights at all; Strata memory-maps everything and computes
from the page cache; vLLM memory-maps safetensors and treats loading as the
one-time transform stage for its quantized kernels. All three positions are
defensible, and the defence in each case is the target machine's memory
model. This volume compares artifact formats, reader designs, transfer
discipline, and load-time materialisation — and draws out the rules that
survive the disagreement.

## 1. Artifact formats: what a "model file" contains

**`.ninfer` v3** (`src/artifact/`) — a single logical file (optionally split
into parts that sit beside the entry file: Flash Next ships 4 files/101 GiB,
GLM 6 files/178 GiB) containing *everything*: weights in final quantised
encodings, model configuration, tokenizer, chat template, and component
resources (vision tower, MTP/DFlash draft weights, PLE tables). Version 3 is
current; v2 upgrades locally. Conversion from upstream checkpoints is
offline tooling (`docs/weight-conversion.md`) — quantisation, calibration,
layout packing, CSF scale compression, and rank slicing are all
conversion-time decisions. Model cards record a manifest + hash per
component (the studied HEAD commit updates exactly such a manifest/hash).

**`.strata`** (`strata_layout.hpp`, `strata_reader.hpp`) — a sectioned file
(6 sections) with 4 KiB-page alignment (v1.x to 0.2.22) or a 16 KiB layout
(newer Inkling packs); the layout header *proves* which layout a file is
(strict checks on section ids, alignment, ranges, overlap) and refuses
ambiguity rather than guessing — alignment is what makes direct
mmap/pinned registration of sections possible. Sections hold dense weights,
experts (`experts.bin` companion in some packs), the routing profile, and an
engram/PLE hash. Beside it, **GGUF** is a first-class citizen (native packs,
multi-shard via `gguf_split.hpp`, a lean Metal reader `gguf_lite.cpp`, and a
vendored HF→GGUF converter), and safetensors is read directly only where a
family ships it (Inkling, DFlash2 draft weights).

**safetensors** (vLLM's default) — tensors stored contiguously with a small
header, designed for mmap slicing without a parse pass; the loader registry
(`load_format` in `model_loader/__init__.py`) also resolves pt, gguf,
tensorizer, runai_streamer, and sharded_state formats. vLLM's loaders are
pluggable in a way the native engines' are not, because its input is "any
checkpoint the ecosystem publishes" rather than "artifacts we converted".

Format lessons that generalise: a deployment artifact should be
*self-describing enough to validate before allocating* (NInfer's framing/
directory checks and startup resource arithmetic; Strata's strict layout
proof); *aligned so its bytes can be consumed at file offsets* (Strata);
*hashed per component* so speculative/draft weights are as versioned as main
weights (NInfer); and *convertible offline* so the serving path never sees a
source-format checkpoint (all three, by conversion, pack production, or
load-time transform respectively).

## 2. Readers: mmap versus pread versus streaming

**NInfer — pread + io_uring, no mmap (deliberate).** The `Reader`
(`src/artifact/reader.h`) "owns the cold directory and lazily opened files…
Encodings are interpreted only for requested objects." Reads are
`ReadSegment` lists (file index, offset, destination offset, bytes) over a
multi-part artifact. Files are read with pread into explicit destinations
(`src/core/io/file.cpp`, including direct-IO mode); grep over `src/artifact`
and `src/core/io` finds **no mmap** — the design deliberately copies into
owned, pinnable, registrable buffers instead of faulting pages in. Bulk reads
go through an io_uring read queue (`read_queue.cpp`): ring initialised once,
files and buffers registered (`io_uring_register_files`,
`io_uring_register_buffers`), fixed-buffer reads (`io_uring_prep_read_fixed`)
submitted in batches — registration removes per-IO syscall overhead on the
multi-gigabyte path, and batching overlaps reads across segments and files.
Laziness is real: optional components (vision, speculative heads,
scoring-only text loads) cost nothing when unused.

**Strata — mmap first.** Experts are memory-mapped from `experts.bin` or
GGUF shards in place; the memory mode decides what happens next (copy all to
pinned RAM / copy only non-GPU / copy the hottest N GiB / compute from the
mapping). Startup readahead (`madvise`/`posix_fadvise` WILLNEED in 128 KiB
steps, `STRATA_READ_AHEAD`) hides cold-drive latency. The strongest form of
the position: the Linux cold-overlap path computes CPU experts *directly
from the page cache* when the tensors' pages are resident — no staging copy
at all. The page cache becomes a free, OS-managed tier of the memory
hierarchy, and on unified-memory systems it is the same physical RAM the GPU
reads.

**vLLM — mmap + streaming loaders.** The default loader mmaps safetensors
shards and copies tensors through weight-processing hooks; the RunAI
streamer loader saturates storage bandwidth with multi-threaded,
S3/direct-read aware streaming overlapped with GPU copies; the sharded-state
loader reads per-rank shards; the tensorizer loader deserialises tensor
streams (including from remote storage); the IPC weight-cache loader lets a
second engine on the machine skip disk entirely. (Checked absence: no
fastsafetensors loader class at this HEAD.)

Why the disagreement is rational: mmap's costs (page faults on the critical
path, no control over residency, awkward pinning) fall on *discrete-GPU,
explicit-copy* machines like NInfer's targets, while its benefits (zero-copy,
page-cache sharing, compute-from-mapping) compound on *unified-memory and
CPU-compute* machines like Strata's. vLLM, serving datacentre GPUs from
fast local or remote storage, optimises a third variable: storage bandwidth
saturation and overlap. **The rule is not "mmap good/bad"; it is "choose the
reader whose fault/bandwidth behaviour matches your memory model, and say
why in the design doc."** For Strix Halo — unified memory, CPU expert
compute in Ugla's future, page cache in the same RAM — Strata's position is
the closer match, with NInfer's laziness (decode only requested objects) and
registered/batched reads as the transferable refinements (Volume 12).

## 3. Load-time materialisation: the one-time transform stage

Every engine pays its format costs exactly once, at load, and the load path
is where the payment is organised:

- **NInfer's materializer** (`src/artifact/materializer.*`,
  `src/core/weight_bank.*`, `weight_view.*`) maps stored encodings to
  `WeightBank`s in the exact layout the kernels registered. `WeightView`
  submatrix views "retain the original geometry and a logical row origin",
  so TP slicing and expert sub-ranges are views, not copies. Rank slicing
  happens *during* loading — each node holds the complete artifact set and
  cuts its slice during materialisation. Residual device-side transforms
  (CSF scale expansion, layout conversion) happen once, at load, on the GPU.
- **vLLM's loaders** fuse, shard, transpose, and repack *as tensors arrive*
  (Marlin packing, FP8 scale handling), so peak load memory is the sharded
  size and no post-load redistribution pass exists.
- **Strata's loader** places all non-expert weights once into a single dense
  device arena (Volume 11), copies experts per the memory mode, registers
  sections for direct upload, and reads the routing profile that seeds the
  expert cache — load is also when the *tiering* is initialised.

Startup memory planning belongs to this volume as much as to Volume 11:
NInfer computes the full budget in order (weights → execution resources →
context pool remainder, 512 MiB headroom) and reports it in the
`StartupReport` *before* the large allocations; vLLM profiles with dummy
weights to size KV before real weights arrive; Strata's `strata-device`
planner prints a FITS verdict from sizes alone. In all three, **a load that
cannot fit fails at startup with arithmetic, not mid-generation with an
allocator exception.**

## 4. Transfer discipline at runtime

Loading ends; transferring never does. The runtime rules converge:

- **Pinned memory is the only host endpoint.** NInfer: `CudaHostView` pairs a
  pinned range with its device-mapping address; copies never stage through
  pageable memory. Strata: pinning is *budgeted* (`pin_budget.hpp`) with
  driver reserves and a named `[pinned-memory-exhausted]` failure, and a
  pinned ring (`pinned_ring.hpp`) recycles staging buffers for PCIe
  transfers. vLLM: preallocated pinned buffers for per-step inputs, copied
  asynchronously on the compute stream's schedule.
- **Copies are batched, coalesced, and row-shaped.** NInfer's `CudaCopyBatch`
  coalesces adjacent runs and refuses appends that would create ordering
  dependencies (forcing an explicit submit + new batch); `copy_rows_async` /
  `copy_host_2d_async` pitched copies match the real workloads (KV/state
  records, expert rows, PLE gathers). Strata batches DMA for KV streaming
  (`dma_batch.hpp`) and uses whole-blob preads on dedicated I/O threads with
  I/O priority control (`io_priority.cpp`) so expert streaming does not
  starve the OS. vLLM makes most per-step "transfer" disappear entirely: the
  persistent input batch turns it into small in-place updates, and IPC rides
  msgspec/ZMQ binary framing rather than HTTP/JSON anywhere near the hot
  path.
- **Synchronisation is contractual, not habitual.** Async overloads document
  that ordering is the caller's, through stream or event; the synchronous
  overload is the exception. Combined with device-resident batch topology,
  the decode loop's host thread does not block on the GPU in steady state in
  any of the three engines.

## 5. The never-loaded table: SSD as a memory tier

Strata's PLE table is the boldest I/O design in the study: 51.2e9 elements /
28.8 GB (`ngram.hpp`: 320,001,536 rows × 160 values, 90 B/row as IQ4_NL) that
is *never* loaded. Each token needs 16 rows, located by a host-side hash of
the last 3 token ids (64-bit multiply/xor, `% vocab_size` against prime-ish
sizes, EOS rules pinned by `ple_parity.cpp`), read through the OS page cache
from the mmap'd shard (`PleTable`, `PleReader`). A few KB of random reads per
token is the entire cost — SSD capacity traded for 28.8 GB of RAM nobody has
to buy. Hy4's engram (`engram.hpp`, `engram_io.hpp`) repeats the pattern.
NInfer's PLE placement axis (`PlePlacement {Auto, Host, Disk}`, NF4 tables,
row gathers per token) is the same recognition in a tiered form: per-layer
embeddings are large, sparsely touched, and latency-tolerant, so they are
the *first* thing to demote. The general rule: **any structure whose
per-token working set is a few rows belongs on the cheapest tier that can
serve a few-row random read** — and hash-embedding tables are the canonical
case. (Ugla already has a PLE mmap design record, `docs/internal/PLE_MMAP.md`;
Volume 12 connects the two.)

## 6. Distributed and disaggregated movement

At multi-node scale the same discipline reappears as protocol design.
NInfer's two-Spark execution prefers a native RDMA backend
(`src/distributed/communication/native/rdma.*`, collectives in
`collective.cu`) over NCCL where available, because at two nodes a
hand-rolled collective tuned to the exact message pattern beats a general
library's overhead; communication is *selected during preparation*.
vLLM's KV connectors (`KVConnectorBase_V1`, NIXL, Mooncake store) ship
prefill KV blocks to decode instances so disaggregated pools each run their
own regime; its weight-transfer package reloads weights in place for RL
loops. Strata's mgpu layer *measures* PCIe link widths (`pcie_link.cpp`)
before choosing P2P vs staged-by-host transport per link. Three scales, one
habit: measure the link, choose the transport at setup, and never let a
transfer decision be re-made per step.

## 7. Decision rules

1. Make the artifact self-describing, aligned, and per-component hashed;
   validate and budget before allocating.
2. Choose mmap vs pread by memory model, in writing: unified memory and CPU
   compute argue mmap/page-cache; discrete GPUs and pinned pipelines argue
   owned buffers with registered, batched reads. Keep the reader lazy either
   way — decode only requested objects.
3. Pay every format transform once, at load, on the destination device;
   shard during load, never after.
4. Pin deliberately, budget pinning, recycle staging through a ring, and
   give pin exhaustion a named failure.
5. Batch and coalesce copies; make row copies first-class; keep ordering
   contractual.
6. Demote sparse-row structures (PLE/engram) to the cheapest tier that
   serves their access pattern — usually the page cache.
7. Measure links before choosing transports, at setup, once.

## 8. Cold start versus warm start: two different loads

Load time splits into two regimes the engines handle differently, and
conflating them produces bad reader design. **Cold load** (page cache empty,
process fresh) is bounded by storage bandwidth and by how much incidental
work the loader does per byte: parsing, transposing, repacking, and
per-tensor syscalls all tax this regime, which is why NInfer's registered
batched reads, vLLM's streaming loader, and Strata's readahead all attack
the same cold path from different sides. **Warm load** (page cache hot —
the common case on a personal machine that runs the same model daily) is
bounded by copies: mmap readers approach zero-copy here (the pages are
already resident; Strata's compute-from-page-cache is the limiting case),
while copy-into-owned-buffers readers pay a memcpy per byte that no
bandwidth figure can hide. This asymmetry is the sharpest practical form of
the mmap-versus-pread argument of §2: on a unified-memory machine with a
warm cache, mmap's warm-load advantage is structural, while its cold-load
fault costs are amortised by readahead; on a discrete-GPU server restarted
by an orchestrator, loads are usually cold and copies are unavoidable
anyway (the bytes must cross PCIe into VRAM), so pread-into-pinned costs
nothing extra. Ugla's regime — one user, one APU, same models daily — is
the warm-load regime, and Volume 12's E1/E2 entries are graded accordingly:
they recommend keeping Ugla's mmap-centred GGUF reading and borrowing
laziness, batching, and readahead, rather than importing NInfer's
pread discipline wholesale against the grain of the hardware.
