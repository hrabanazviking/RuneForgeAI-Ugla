# Qwen4 quantized KV and backend-qualified attention

**Author:** Véyrúnn Mímisdóttir | 2026-12-26 | P1 proposal, not implemented  
**Owner:** Qwen4 family, memory campaign MC6/KQ, scheduler and cache owners. Read against Ugla main a6d1d65bd69339488e5a3e41c00b9b07dd72347c.

## Current source evidence

The [Z13 briefing](https://github.com/hrabanazviking/RuneForgeAI-ASUS-z13-Linux-Fixes/blob/885c880730ab1c386490286994230dc128605098/research/2026-12-26-local-ai-inference.md) gives same-APU Vulkan/HIP measurements, not a Gufo/Ugla backend comparison. Optimize on actual gfx1151 with the same workload. Do not implement a second governor.

- [src/mem/kv_dtype_policy.hpp](../../../src/mem/kv_dtype_policy.hpp) already has KvDtype, KvRowBytes, KvDtypeSupport, AdmissionDtype and the M5 demand-to-supported downgrade. The stamp, charge and log already agree. Never fix this by unconditionally setting q8_0 true. The current row-size routine multiplies unchecked; prove positive width and overflow checks at the actual allocation boundary.
- [Qwen4 stamp](../../../src/families/qwen/qwen4exp_engine/kv_dtype_stamp.hpp) already versions checkpoint v3, keeps v2 as fp16 forever and marks quantized compatibility identities. Retain legacy fp16 byte compatibility.
- [Engine API](../../../src/families/qwen/qwen4exp_engine/engine.hpp) exposes stamped sessions and capacity estimates; [engine.cpp](../../../src/families/qwen/qwen4exp_engine/engine.cpp) delegates ProbeKvDtypeSupport to the executor.
- [HIP attention](../../../src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp) confirms StoreKvKernel, RerotateKeysKernel, AttentionKernel and WmmaCausalAttentionKernel use half storage. A quantized storage type must reach all relevant paths, not just the governor.
- [Pressure governor](../../../src/mem/pressure_governor.hpp) already owns scheduler-thread rung evaluation and async restore/eviction feeds. [MEMORY_PRESSURE](../MEMORY_PRESSURE.md) describes previous capped Gemma F16 tests, not quantized Qwen qualification.

## Design

Implement Q8_0 storage first, 34 bytes per full block of 32 values (binary16 scale, 32 signed int8 values). Choose the exact existing GGML quantizer/rounding and independent reference; distinguish byte format from weight quant kernels. Do not assume every head dimension is block-aligned: initially require head-local multiples of 32 so each attention head can read without crossing a block; reject unsupported shapes. FP16 remains 2 bytes/value. Q4_0 at 18 bytes/block needs a separate correctness/performance campaign. For aligned equal K/V rows, raw Q8_0 payload = 53.125% of equal FP16 (46.875% reduction); actual session saving is smaller/different with alignment, scratch, recurrence, drafts and other buffers. The 1M-context FP16 ~24.6 GB prior project estimate is not a newly measured value.

A single layout owner should calculate row strides, per-region checked extents, alignment padding, layer offsets and actual allocation bytes, shared across allocated backing, workspace price, restore size and admission. Distinguish logical token/depth, head stride, row stride and byte offset. Preserve typed slots and validation. For Q8, use raw byte loads/stores or explicitly packed wire format; never assume native struct sizeof is 34 bytes. For all layouts handle zero, overflow, ragged head, multi-layer indices, alignment and bounds before allocation.

### Proposed C++20 checked geometry and gate

Place an internal helper beside the existing policy/layout code (not a public extension API). This is complete checked arithmetic for one rectangular K or V region, to be called by continuation_layout and admission estimators with actual backend row alignment; call separately for K and V and sum using checked arithmetic in the owner. It does not itself dispatch GPU kernels.

~~~cpp
#include <cstddef>
#include <limits>
#include <optional>

enum class Storage { fp16, q8_0, q4_0 };
struct Region { std::size_t row_bytes, stride, bytes; };

std::optional<Region> checked_region(
    Storage dtype, std::size_t heads, std::size_t head_dim,
    std::size_t rows, std::size_t alignment) noexcept {
    using S = std::size_t;
    constexpr S max = std::numeric_limits<S>::max();
    if (!heads || !head_dim || !rows || !alignment ||
        (alignment & (alignment - 1))) return std::nullopt;
    S blocks = head_dim, block_bytes = 0;
    switch (dtype) {
      case Storage::fp16: block_bytes = 2; break;
      case Storage::q8_0: block_bytes = 34; break;
      case Storage::q4_0: block_bytes = 18; break;
      default: return std::nullopt;
    }
    if (dtype != Storage::fp16) {
        if (head_dim % 32) return std::nullopt;
        blocks /= 32;
    }
    if (blocks > max / block_bytes) return std::nullopt;
    const S per_head = blocks * block_bytes;
    if (heads > max / per_head) return std::nullopt;
    const S row = heads * per_head;
    const S pad = (alignment - row % alignment) % alignment;
    if (row > max - pad) return std::nullopt;
    const S stride = row + pad;
    if (rows > max / stride) return std::nullopt;
    return Region{row, stride, rows * stride};
}

struct KvQualification {
    bool store, single_decode, causal_prefill, restore,
         rollback, rotary_extension, quality, hardware;
    [[nodiscard]] bool complete() const noexcept {
        return store && single_decode && causal_prefill && restore &&
            rollback && rotary_extension && quality && hardware;
    }
};
~~~

Map Storage to the existing mem::KvDtype (do not maintain duplicate enums in production); make layout price authoritative instead of duplicating KvRowBytes. In the executor's ProbeKvDtypeSupport, require compiled kernels and reviewed qualification for the exact model/layout, backend, device architecture and its supported modes. Return q8_0 only after complete() for the supported context/modes; preserve q4_0=false. If rotary extension is unsupported, do not advertise Q8 for a session that can extend; a future explicit fixed-context capability may be qualified separately. Configuration cannot override unsupported operations. Do not reprice a live session on pressure.

## Kernel and cache work

1. Add packed Q8 store for post-RoPE K and V, using one block owner and deterministic round/saturation; use existing binary16 and quant definitions, independently test all-zero, tiny/nonfinite, negative, tails, multiple heads and tokens. Build out-of-place K/V regions and publish written token only after both complete and GPU event signals.
2. Add packed-load scalar decode path to AttentionKernel. Accumulate QK, softmax and V reduction with explicitly validated FP32 semantics; preserve masks, sink/sliding-window/GQA mapping, scale, softcap and order. Decode directly per tile, no whole-cache fp16 staging.
3. Implement WmmaCausalAttentionKernel prefill from bounded LDS dequant tiles; qualify tile sizes, partial tiles, ragged batches and mixed sequence lengths. Preserve actual reference reduction/rounded products; profile register spills and occupancy rather than assuming benefit.
4. YaRN: the existing rerotation assumes half rows. First qualify Q8 at fixed rope epoch. For changing epoch prefer immutable original/unrotated keys only if the mathematical reference proves equivalence and all storage/read costs are priced; otherwise reserve separate packed destination + bounded fp32/half scratch, dequantize each tile, apply exact old-to-new rotation and requantize once, validate and atomically swap metadata/pointers after stream completion. A crash/cancel leaves source authoritative. No in-place mutation of shared prefixes. Repeated quantization drift is a first-class quality test; reject extension if it fails.
5. Propagate dtype and geometry through continuation layout/adapter, remap compatibility identity, checkpoints, spill, prefix reuse, draft acceptance/rollback and cancellation. Add format version if byte layout changes; distinguish layout and rope epoch in identity. Old fp16 checkpoints remain fp16 and cannot be interpreted as Q8. Validate lengths/digests before restoring and release every failed claim exactly once. A rejected prefix must not leave published dirty rows.
6. Reserve weights, true KV backing, peak temporary prefill/attention and rollback scratch before work. Use existing governor's pass width and microbatch caps. Account real allocated/remapped bytes and external broker claims (separate logical promise from physical backing without doubling). No live session backend switch. Do not add duplicate knobs.

## Performance and quality acceptance

- Extend tests/mem/kv_admission_stamp_test.cpp and governing policy tests with Q8 capability-off/fallback, exact charged layout, missing/stale telemetry, cross-dtype checkpoint/refusal and no false success at hard stop. Geometry unit cases: fp16 head 64 × 4 × 100 = 51200 B at alignment 1; Q8 = 27200 B; 256 alignment gives Q8 stride 512 (no saving for that alignment). Invalid head width 63, alignment 3, zero, overflow.
- Add operator tests in the family: independent block oracle, CPU attention reference for GQA and masked/prefill/decode, worst/adversarial values, reference logits across n_ubatch-1/n_ubatch/n_ubatch+1, context 4K→16K→32K→64K and only then longer under admitted budget. Test YaRN identity/epoch extension multiple times and rollback after cancellation. Test old checkpoint restore, wrong layout/dtype/epoch, truncated payload, shared prefix, mixed dtype sessions and dirty tail.
- Set numerical acceptance before measurement: compare actual FP32/fp16 baseline logits/quality, absolute error and cosine/perplexity with model-owner thresholds, deterministic greedy where appropriate; do not demand identical greedy output for deliberately lossy quantization without an agreed quality basis. Preserve current fp16 behavior bitwise where supported. Record observed errors and any unstable output.
- Benchmark same engine hash/model digest/power/kernel/runtime, exact prefill prompt and actual depth, quant/type, batch, slots, cold/warm cache. Record prefill and completed decode separately, TTFT/p95, allocated and live bytes, workspace, peak UMA, restore warnings, cancellation cleanup. Use tools/prof/prof.py and affected targets, canonical nix flake check and focused gpu-test per AGENTS.md. Follow the kernel optimization skill; keep a winning default only after correctness and matched timing pass; record experiment evidence. Do not infer Vulkan support from an external benchmark or claim unimplemented backend paths.
- Run long-context/cache functional suite for continuation changes; no model-skip counted as quality pass. Roll back to fp16 on new admissions if qualified Q8 fails; existing Q8 sessions are drained or explicitly refused, never reinterpreted. Defer Q4 until Q8 qualified.

## Order of delivery

KQ-1 layout/overflow and pure gates → KQ-2 store + scalar decode and placement → KQ-3 causal prefill and bounded scratch → KQ-4 rotary, rollback and persistence → KQ-5 numerical, pressure, exact-device and performance gates → KQ-6 capability activation only for proven shapes/modes; coordinate with Aesir contract and MimirAlloc. Existing governor remains in charge throughout. User requested documents only; snippets are proposed units, not merged production code or claimed kernel results.

**Documentation-stage smoke test:** compiled the exact C++20 geometry/gate unit with G++ (-Wall -Wextra -Werror); equality, alignment, invalid width/zero/overflow and false-to-true qualification-vector checks passed. No Ugla build, HIP kernel or real-device tests.
