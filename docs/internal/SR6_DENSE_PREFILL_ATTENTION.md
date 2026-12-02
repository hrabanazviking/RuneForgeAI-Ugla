# SR6 — dense-Qwen3 prefill attention (item 6 candidate #1)

Worker sr6q, branch yrsa/sr6-dense-prefill-attn, base d88c9dea.

## Root cause
Zen 4B IQ1_S fixture is qwen3 32 Q heads / 8 KV heads / head_dim 128.
Prefill dispatch (prefill_chunk.cpp) tries WMMA then tiled, both gated on
IsTiledAttentionSupported = exactly (24,4,256) + F16 caches, so Zen fell to
the scalar BatchedAttentionKernel (full-KV re-read per query, O(chunk^2)).
rocprofv3 at pp4096 (pristine d88c9dea build): BatchedAttentionKernel =
89.3% of kernel time (34.14 s of 38.2 s, 108 launches).

## Fix
- attention_policy.hpp: tiled admission admits (24,4,256) OR (32,8,128);
  new IsWmmaAttentionSupported keeps WMMA at exactly (24,4,256) (the shared
  predicate widening trap avoided); attention_wmma.hip launcher switched.
- attention_tile.hip: QwenTiledAttentionKernel templated on <HeadDim, Gqa>
  with (256,6) and (128,4) instantiations; widths and scale
  (1/sqrtf(head_dim); exactly 1/16 at 256) are runtime args; pack kernel
  gains a runtime-width overload for non-256 shapes. Llama/WMMA/scalar/
  decode paths untouched.

## Speed (gufo bench, Zen 4B IQ1_S, purpleraider)
Baseline (pristine binary, r=2): pp512 1296.54, pp2048 571.65, pp4096 223.90 t/s.
Interleaved A/B (r=1): base pp512 1146.48 / pp2048 510.31 / pp4096 214.71;
fixed pp512 1155.62 / pp2048 1558.26 / pp4096 1195.81 t/s.
pp2048 ~3.1x, pp4096 ~5.6x; pp512 unchanged (below the 1024 tiled threshold).

## Fidelity
- Zen shape vs scalar oracle: --validate-prefill 1024 top1_match=yes
  (271/271) on the fixed build; greedy generation (128 tokens, temp 0,
  seed 42, ~2300-token prompt) byte-identical base vs fixed (md5
  10e174f8d9089b2435e8f70314158b57, 563 B both).
- Existing (24,4,256) shape: scale is exactly 1/16 as before; policy test
  extended (Zen positive, cross-mutations reject, WMMA rejects 128);
  qwen_attention_wmma_prefill_ops_test and all qwen_attention_* tests pass.

## ctest (gpu-test preset, full suite)
365/377 passed. Failures (12) all documented: allowed set members
qwen_chat_template_test, check_extension_isolation_test,
extension_target_ownership_gate; proven pre-existing kernel_resources_test,
persistent_deltanet_test, qwen_ssm_ops_test; unbuildable-at-base
qwen_image_21_weight_upload_test + inference_backend_gpu_test (Not Run);
qwen38_flash_next x3 (fixtures absent); interface_bench_test failed under
full-suite load and passes solo (load-sensitive class). No growth.
