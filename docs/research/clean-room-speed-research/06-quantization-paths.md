# 06 — Quantization Paths Across the Three Engines

Quantization is the single largest speed lever in modern inference, and it is
pure arithmetic: decode is bandwidth-bound, tokens per second ≈ bandwidth ÷
bytes read per token, weights dominate the bytes, so every bit removed from
the stored weight is a bit not read. A 4-bit weight moves one quarter of
BF16's bytes over the bus. But the three engines organise quantization very
differently — as a conversion-time format zoo (NInfer), as pack-driven
pluralism inherited from an ecosystem of quantisers (Strata), and as a
per-layer method system resolved from checkpoint declarations (vLLM) — and
the organisational choice determines where new formats land, who pays for
repacking, and how mixed precision is expressed. This volume compares formats,
layouts, dequant fusion, activation quantization, KV quantization, codebooks,
the FP8/NVFP4/NF4 family, and per-matrix scheme selection.

## 1. The shared invariants

Three invariants hold in every fast path of every engine, and violating any
one of them forfeits most of the win:

1. **Dequantisation is fused into the consumer.** Weights are never expanded
   to a scratch BF16/FP16 buffer for decode. The GEMM/GEMV kernel expands
   packed values in registers/shared memory inside the multiply loop, so the
   packed size is also the traffic size. (Strata's prompt path is the
   deliberate exception at large row counts, where dequantise-to-FP16 + BLAS
   wins on tensor-core efficiency — a measured exception, tabulated per
   format × backend in its `docs/QUANTS.md`.)
2. **Quantization is decided before serving.** Calibration, layout choice,
   and repacking happen at conversion time (NInfer), pack time (Strata), or
   load time (vLLM's Marlin repack) — never per token. The only runtime
   quantization on the hot path is *activation* quantization, and it is
   fused into the preceding epilogue.
3. **Scheme selection is per matrix, not per model.** Every engine dispatches
   per tensor/layer in practice, because sensitivity is per matrix: routers
   stay F32, embeddings and shared experts sit at higher precision, routed
   experts take the aggressive formats, and specific layers get precision
   "islands" where measurement demands them.

## 2. Format inventories

**NInfer** (`src/core/weight.h`: `QType`, `QuantLayout`) — fifteen weight
encodings: groupwise integer Q4/Q5/Q6 at group 64 and Q8 at group 32 (FP16
scales); BF16/FP32/INT32; NVFP4 in Divide and Multiply scale-operation
variants; NF4 at group 16 with FP8-E4M3FN scales; FP8 row-scaled (BF16 scale
per row), FP8 block-scaled at 128×128 (BF16 or FP32 scales) and 64×64; and
MXFP8 (OCP microscaling). Ten physical layouts form a second, orthogonal
axis, including block-scale layouts pre-tiled to MMA shapes
(`BlockScaleK16M128x4`, `BlockScaleM128K128`) and `Csf32`, a compressed scale
format whose view (`Csf32ScaleView`) carries bases, nibbles, offsets, page
bases, and an exceptions list for outlier scales.

**Strata** (`docs/QUANTS.md`, `engine/src/quant/`) — the widest inventory,
because it consumes an ecosystem: GGML K-quants (Q2_K…Q6_K, Q4_0/Q5_0/Q5_1/
Q8_0 super-blocks); I-quants (IQ1_M, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL —
codebook formats); Strata-native S formats (S2/S4/S5/S6/S8, Q4S, Q4M for
Metal); FP16/BF16; FP8 E4M3 and MXFP8; NVFP4 (E2M1 values + UE4M3 scales per
16); TQP trellis formats and TurboQuant-style TQ on CPU; INT8 experts. Its
own quant library builds with no ggml dependency (enforced by
`tools/check_no_ggml.py`), while the vendored ggml serves CPU i-quant experts
and parity-oracle duties.

**vLLM** (`vllm/model_executor/layers/quantization/`) — a method per scheme:
FP8 (`fp8.py`, ModelOpt, FBGEMM), AWQ (`auto_awq.py`), GPTQ (`auto_gptq.py`),
Marlin/Machete kernel families for the 4-bit methods, compressed-tensors as
the format-agnostic declaration layer (W8A8, W4A16, W4A8, FP8, NVFP4, MX),
MXFP4 (`mxfp4.py`), W4AFP8, INT8 experts (`experts_int8.py`), MoE weight-only
N-bit (`moe_wna16.py`), TorchAO, Quark, INC, Humming, TurboQuant (KV), GGUF,
and an `online/` path that quantizes unquantized checkpoints at load.

The inventories overlap almost completely at the level of *numbers* (4-bit
groupwise integer, FP8 block-scaled, FP4 microscaling appear everywhere) and
diverge at the level of *plumbing*: who declares the scheme, in what file,
and which kernel registry resolves it.

## 3. Layouts and repacking: paying once, at the right time

A quantized weight is useless unless its bytes lie in the order the kernel's
inner loop wants to read them — interleaved nibbles for tensor-core
pipelines, scales planar or interleaved per the MMA's appetite, rows
pre-tiled to the tile shape. All three engines therefore repack, and all
three repack *before* the hot loop:

- **NInfer** pushes repacking furthest back: the `.ninfer` artifact stores
  weights in their final layout (conversion-time decision per matrix), so
  the loader materialises without transposition. CSF scale compression is
  also conversion-time; any device-side transform left over happens once at
  load on the GPU.
- **vLLM** repacks at load: Marlin's interleaved layout is produced by the
  loader's weight-processing hooks as tensors arrive (simultaneously with TP
  sharding, in packed format where the scheme allows), so peak load memory
  is the sharded, packed size and no post-load pass exists.
- **Strata** inherits layouts from its packs (GGUF super-block layouts, the
  `.strata` container's section layouts) and adds layout *invention* where a
  kernel needs it: the MMVQ interleaved activation layout
  (`docs/MMVQ_IL_TABLE.md`, lanes reading consecutive nibbles without bank
  conflicts), the bit-plane layout for the 248K-vocabulary LM head
  (`vhead_bitplane.cu`, streamed as integer planes with DP4A dots), and
  Metal's prepared-activation planes (4 planes + per-16 sums).

The general rule: **the layout is part of the format**. A "Q4 kernel" is
really a (Q4, layout) kernel, and engines that treat layout as an afterthought
end up paying a transpose per load or, worse, per step.

## 4. Fused dequantisation, kernel by kernel

The inner-loop mechanics differ by format family:

- **Groupwise integer (Q4/Q5/Q6/Q8):** nibble/byte unpack, scale (and min, for
  K-quant super-blocks) applied per group inside the dot product. NInfer's
  kernels are shape-specialised per format; Strata templates its grouped
  kernels per format (`iq_kernels.cu`) and uses DP4A integer dots where the
  format allows (activations quantised to Q8_1 on the fly,
  `quantize_act.cu`, interleaved `q8_1_il.cuh`); vLLM's Marlin hides
  INT4→FP16 conversion inside the GEMM via fast integer-to-float tricks and
  LOP3 bit manipulation.
- **Codebook (I-quants, NF4):** the stored nibble indexes a lookup table held
  in registers/shared memory; dequant is a LUT read. This trades ALU/table
  pressure for bytes — the right trade when bandwidth is the wall. Strata's
  CPU codebooks (`iq_avx512.hpp` etc.) and NInfer's NF4 (`src/core/nf4.*`,
  group 16 with FP8 scales, used e.g. for Qwen4's PLE tables) are the same
  idea at different group sizes. vLLM's GGUF path inherits the same formats
  through its loader.
- **Block-scaled FP8/FP4:** scales are per-block (128×128, 64×64, or
  microscaling groups of 16/32 with shared exponents — MXFP8, NVFP4's UE4M3
  per-16 scales, MXFP4), mapping directly onto Blackwell-class block-scaled
  MMA where present, and onto scale-apply-in-epilogue pipelines elsewhere.
  NInfer folds even the scale *operation* (Divide vs Multiply) into the
  kernel so NVFP4 and NVFP4_MUL share bodies. Strata's NVFP4 has a native
  sm_120 decode path plus CPU AVX2/AVX-512 fallbacks — the same format,
  three execution substrates.
- **CPU execution:** offloaded experts execute in their stored format on CPU
  in both native engines (NInfer's shape-specialised CPU kernels; Strata's
  ISA-tiered AVX families) — dequant fusion is not a GPU-only discipline,
  because a CPU expert path that expanded weights to FP16 would double its
  RAM traffic and halve its value.

## 5. Activation quantization

Weight-only quantization halves the problem; W8A8/W4A4 schemes also quantize
activations, and the quantization of activations must itself be fused or it
becomes the extra pass that eats the win. The pattern in all three engines:
the preceding op's epilogue (or one small fused kernel) emits the quantised
activation *and* its scale in the layout the GEMM wants. NInfer's commits
name it directly ("vectorize FP8 A8 quantization", "fuse shared FP8
quantization" — the shared expert's activation quantization fused into its
path); Strata quantises activations once per row to Q8_1 blocks and reuses
them across *all* experts of the layer (the activation-side cost is paid
once per layer, not once per expert — a multiplier that matters at top-10
routing); vLLM keeps a fusion directory for exactly this
(`fused_act_quant.py`, `act_nvfp4_quant.py`, `relu2_fp8_quant.py`) and its
compile passes perform norm+quant and activation+quant fusions at graph
level. Per-row activation scales precomputed into a blocked layout (Strata's
Metal `Act` planes with per-16 sums) are the layout-level version of the same
idea.

## 6. KV quantization as a quantization path

Volume 05 covers KV formats as cache policy; as *quantization* they add two
distinctive techniques. First, **rotation**: outlier channels make naive
4-bit KV unusable, and both native engines rotate before quantising —
Strata by the orthonormal 256-point Walsh–Hadamard matrix (scores unchanged
because `<Hq,Hk> = <q,k>`; the FWHT is itself a kernel, `fwht256_cuda`),
NInfer by a per-head rotation/scaling folded into the stored key (`R*K`
stored, `R*q` logits, `R^T` after the value reduction), including the
asymmetric K8V4 split (8-bit rotated keys, 4-bit rotated values). Second,
**scale placement**: scales live in planes inside the same cache records
(NInfer) or in the cell accounting (Strata: 18 B per 32-block including the
fp16 scale), so the quantised cache needs no side allocator. vLLM's FP8 KV
(per-layer scales) and TurboQuant represent the registry-era versions. The
quality accounting is part of the path: Strata publishes its KV formats'
perplexity costs beside their byte counts, and any adopter should do the
same — KV quantization is the one scheme whose error compounds with context
length.

## 7. Per-matrix scheme selection and calibration provenance

Mixed precision is allocated by sensitivity, and the engines differ in where
the allocation is recorded:

- **NInfer:** in the artifact, at conversion, per matrix — the model cards
  read like scheme maps ("Mixed NVFP4/Q8/NF4", "row-scaled FP8
  projections/head", "W4A4 NVFP4 routed MoE experts", NF4 PLE). Calibration
  is a conversion-time property ("Calibrated NVFP4"); the runtime has no
  calibration path at all (checked and absent).
- **Strata:** in the pack, per tensor per layer — e.g. UD-Q4_K_XL's gate/up
  Q4_K, down Q5_1, Q8_0 islands in layers 2/4/30/46/47, attention/SSM/shared/
  PLE/embedding at Q8_0, router at F32. Its own packs add routing-aware
  calibration (GSQ-RCO style: error compensation informed by real
  routing/activation data) and expert pruning as a pack-level technique.
- **vLLM:** in the checkpoint's declared scheme, resolved per layer by the
  quant method system; AWQ/GPTQ/ModelOpt checkpoints carry their scales and
  their calibration provenance with them; the `online/` path computes scales
  at load for checkpoints that arrive unquantized — the only runtime
  calibration among the three, and explicitly a load-time, not per-token,
  cost.

The transferable lesson is that **scheme selection wants a map, not a flag**:
a per-matrix scheme table, produced by whoever calibrated the model,
consumed mechanically by the loader, and auditable after the fact. Engines
that expose quantization as one global `--quant q4` switch force their users
to re-derive the map by trial and error.

## 8. What quantization does not solve

Honesty requires the limits. Quantization reduces bytes; it does not reduce
the *number* of distinct weights a token touches (MoE routing breadth is a
separate problem — Volume 02 §7's tiering), it does not help compute-bound
prefill beyond tensor-core rate (and at large row counts Strata deliberately
falls back to FP16+BLAS for some formats), and its quality cost is real and
format-specific: codebook formats at 1–2 bits are a different quality regime
from 4-bit groupwise, whatever the byte arithmetic says. Every engine in
this study keeps BF16/FP16 dense paths for the matrices where quantization
does not pay, and the format zoos exist precisely because no single scheme
wins everywhere. The correct mental model is a *portfolio*: per-matrix
scheme selection over a kernel inventory that covers the portfolio, with
fused dequant everywhere and calibration provenance recorded. That portfolio
view — not any individual format — is what Volume 12 recommends Ugla adopt
as policy, on top of the GGUF format base it already has.

## 9. Worked byte arithmetic for the portfolio view

The portfolio view becomes concrete with one layer's numbers. Take a routed
expert of hidden 2048 × intermediate 512 (NInfer's registered shape
`h2048_i512_e256_k8`): gate, up, and down matrices total roughly
2048×512×2 + 512×2048 ≈ 3.1M parameters per expert. At BF16 that expert is
~6.3 MB read from memory every time it fires; at Q4 groupwise it is ~1.6 MB
plus scales; at IQ2-class codebook formats it approaches ~0.9 MB. A token
firing 480 experts (Strata's Flash-Next accounting: top-10 × 48 layers)
therefore reads on the order of 3.0 GB (BF16), 0.77 GB (Q4), or 0.43 GB
(IQ2-class) of expert bytes if *nothing* is cached — which is precisely
Strata's published 1.2–2.5 GB/token range once its real format mix and
residency are accounted. Three conclusions follow arithmetically, not
rhetorically. First, format choice and residency are *multiplicative*
levers on the same term: a Q4 expert that is resident in VRAM costs a VRAM
read; the same expert at BF16 from the file tier costs an SSD read roughly
two orders of magnitude slower per byte *and* four times the bytes. Second,
this is why every engine's quantization roadmap is inseparable from its
tiering roadmap — a format roadmap alone optimises only one factor.
Third, activation quantization's value scales with routing breadth: at
top-10, a per-row activation quantisation reused across experts ( §5) is
paid once for ten consumers, while a per-expert activation quantisation is
paid ten times for one row — the difference between a rounding error in the
budget and a visible line item.

The same arithmetic explains the engines' otherwise puzzling format
conservatism for *dense* matrices. A dense projection fires for every token,
so its bytes are certain; but it also has no residency lottery — it is always
resident — so the only question is kernel efficiency at its shape, and at
prefill shapes tensor-core FP8/BF16 paths can beat a 4-bit path whose
dequantisation competes with MMA throughput. Hence the observed pattern in
all three trees: aggressive formats concentrate exactly where residency is
scarce and shapes are GEMV-like (routed experts, KV), and conservative
formats persist where shapes are GEMM-like and residency is free (dense
projections at prefill, routers, embeddings read once per token at small
width). A scheme map (Volume 12, F1) that ignores this shape/residency axis
will misplace precision in both directions.
