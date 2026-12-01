# SR6C -- llama serve-path component-cache capture fix (item 6 candidate #2)

Date: 2026-12-01. Tree: yrsa/sr6-cache-capture off d88c9dea. Venue:
purpleraider, side instances only, GPU legs under the campaign flock.

## Defect
On the llama serve path every component-cache capture failed with
"ledger reserve requires a nonzero allocation category"
(capture_failed + snapshot_skipped), so captures stayed 0 and prefix
reuse never happened. Root cause: ExecutionHistory::Capture issues
full append-row chunks as kBackingAssigned payload requests;
ResourceLedger::Reserve() throws for kBackingAssigned /
kBackingMaterialized (pool-only categories); the llama runner's host
allocator in CreateComponentCacheResources called Reserve()
unconditionally. Other families delegate to the HIP pool
(TryAcquire + Convert) or ReserveBacking, which is why only llama
was affected.

## Fix
src/models/llama/runner.cpp (+14/-1): in the allocate lambda, a
kBackingAssigned request is admitted via ledger.ReserveShared(bytes)
-- the ledger's outside-the-pool committed charge; after Convert()
its category is kBackingMaterialized, exactly what
Payload::Committed / ValidatePayload require. Other categories keep
the existing Reserve() path.

## Proof (SmolLM2-1.7B IQ1_S, greedy, seed 1234, cache_prompt=true)
Paired before (pristine d88c9dea) / after (fixed), same harness,
growing shared-prefix sequence (142..329 prompt tokens, 16 gen):
- BEFORE: captures=0 on all 10 requests; capture_failed x4 in the
  server log with the exact ledger reason; reuse=none throughout;
  329-token repeat prefill 1506 ms.
- AFTER: captures>=1 on every request, zero capture_failed; the
  329-token repeat restores 264 tokens from RAM (reuse=ram,
  selected_tokens=264, cache_n=264) and its prefill drops to
  469 ms (~3.2x faster than the before repeat).
- Byte-identity: greedy output sha256 identical before vs after at
  every prompt size, including the RAM-restored response (329-token:
  f91e7182d552..., cold == warm == before). A separate 48-token pair
  at 329 tokens also matched exactly (8870a97a...).

## Battery
Full gpu-test ctest (377, CUDA_VISIBLE_DEVICES= so GPU tests fail on
no-device in BOTH trees): fixed tree 54 failures, pristine base 54
failures, failure sets byte-identical -- zero growth; the set is the
documented allowed five plus no-device artifacts of the hidden-GPU
environment. All cache_* and component_text_cache tests pass. The
full build's only failing target is the documented pre-existing
unbuildable qwen_image_21_weight_upload_test (identical at base).
