#ifndef GUFO_MODELS_GEMMA4_LAYER_SCALAR_HPP_
#define GUFO_MODELS_GEMMA4_LAYER_SCALAR_HPP_

#include <cstddef>

namespace gufo::models::gemma4 {

/// The per-layer output scale: `blk.<i>.layer_output_scale.weight`, one F32
/// value per block, bound into `LayerWeights::output_scale` by the weight
/// binder (weights.cpp). PLE_SPEC.md section 6 pins its application point:
/// it multiplies the WHOLE block output, after every residual add of the
/// block (attention, FFN and, once F16-022 lands it, the PLE residual add),
/// as the block's last operation, before the result becomes the next
/// block's input (HF modeling_gemma4.py:1410; llama.cpp gemma4.cpp:422-426).
/// It never scales only one branch, and a present tensor is never
/// defaulted to 1.0: the ladder values are 0.06103515625 (blk.0) through
/// 0.88671875 (blk.37) (PLE_CENSUS.md section 4).
///
/// This is the one named op the block layer loops call at that point. The
/// CPU reference loop calls it today; the HIP kernels fuse the same
/// multiply into their finish kernels ((x + normed branch) * scale in
/// PostFeedForwardNormKernel and MoeFinishKernel, hip/kernels.hip.cpp and
/// hip/moe.hip.cpp), which is the identical operation at the identical
/// point. F16-022's PLE residual add slots in BEFORE this call.
inline void ApplyLayerOutputScale(float* block_output, std::size_t count,
                                  float scale) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    block_output[i] *= scale;
  }
}

}  // namespace gufo::models::gemma4

#endif  // GUFO_MODELS_GEMMA4_LAYER_SCALAR_HPP_
