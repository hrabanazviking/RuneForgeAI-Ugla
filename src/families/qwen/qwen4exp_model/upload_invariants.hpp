#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_UPLOAD_INVARIANTS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_UPLOAD_INVARIANTS_HPP_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4exp {

/// One tensor a complete upload must carry, with the label a failure
/// names. `source` is the weight-source tensor that must be non-empty.
struct RequiredTensor {
  const TensorRef* source;
  std::string_view label;
};

/// The tensors of one layer an upload must not lose, derived from the
/// Binder's kind logic in weights.cpp (Binder::Layer / Binder::Mixer):
/// every layer carries both hyper-connection mixers (with inject) and
/// the full MoE block; a linear (Gated DeltaNet) layer carries the SSM
/// tensors instead of the attention/indexer tensors; PLE tensors are
/// required only on the PLE layer (`ple`); the nextn tensors only on
/// the MTP draft block (`nextn`), whose head mixer has no inject.
/// Kind-inapplicable tensors are never listed, so their emptiness stays
/// legal (PLE on non-PLE layers, SSM on attention layers, nextn on
/// trunk layers, head-mixer inject).
[[nodiscard]] std::vector<RequiredTensor> RequiredLayerTensors(
    const LayerWeights& layer, bool ple, bool nextn);

/// The trunk tensors an upload must not lose: token embedding, output
/// head, and the head mixer's norm/down/up (its inject is absent by
/// construction in Binder::Mixer with_inject=false).
[[nodiscard]] std::vector<RequiredTensor> RequiredModelTensors(
    const ModelWeights& weights);

/// Fails, naming the first listed tensor that is empty. A tensor's own
/// bound name wins over `label` when it has one.
[[nodiscard]] bool CheckRequiredPresent(
    const std::vector<RequiredTensor>& required, std::string* error);

/// Source-side completeness for a whole upload: every required tensor
/// of the trunk, of each layer (PLE/nextn from `weights.config`), and
/// of the MTP block when `mtp` is non-null must be non-empty. This is
/// the check the WeightSource route was missing: Binder::Get enforces
/// it for GGUF (required=true), but a source-built ModelWeights whose
/// traits accept weights otherwise loads with null device tensors.
[[nodiscard]] bool ValidateUploadCompleteness(const ModelWeights& weights,
                                               const MtpWeights* mtp,
                                               std::string* error);

/// How a layer's MTP projection is supplied (weights.hpp LayerWeights):
/// the combined GGUF nextn_eh_proj rows, the two separate halves, or
/// neither. Exactly one half is an error the upload must fail, not a
/// silent null projection.
enum class MtpProjectionForm { kNone, kCombined, kSeparateHalves, kHalfOnly };

/// Separate halves are preferred when both are present: they upload
/// directly, while the combined form needs a split allocation that a
/// following halves upload would orphan and double-count.
[[nodiscard]] constexpr MtpProjectionForm SelectMtpProjectionForm(
    bool has_combined, bool has_embedding, bool has_hidden) noexcept {
  if (has_embedding != has_hidden) return MtpProjectionForm::kHalfOnly;
  if (has_embedding) return MtpProjectionForm::kSeparateHalves;
  return has_combined ? MtpProjectionForm::kCombined : MtpProjectionForm::kNone;
}

/// One tensor's shape invariants for DeviceTensor formation (D9):
/// DeviceTensor stores cols/rows/experts as uint32 while TensorRef
/// carries uint64, so a dimension at or above 2^32 would wrap silently
/// in Copy/CopyAsQ8_0/UploadWidened while the allocation used the full
/// SizeBytes(). A non-empty plain tensor (no format_state) whose
/// RowBytes() is 0 -- a type/block mismatch, e.g. cols not a multiple
/// of the block -- would be read with a zero row stride by
/// EncodeRowsAsQ8 and sized 0 by Copy. Both fail the load, named.
[[nodiscard]] bool CheckTensorShape(const TensorRef& tensor,
                                    std::string* error);

/// CheckTensorShape over every tensor of the model (required and
/// optional alike) and of the MTP block when present. Run as part of
/// ValidateUploadCompleteness, before any DeviceTensor is formed.
[[nodiscard]] bool ValidateUploadShapes(const ModelWeights& weights,
                                        const MtpWeights* mtp,
                                        std::string* error);

/// Types UploadWidened can widen: F16 and BF16 narrow/widen exactly and
/// Q5_K dequantizes. Anything else must fail, never be reinterpreted
/// as BF16 bytes.
[[nodiscard]] constexpr bool WidenedTypeSupported(core::GgmlType type) noexcept {
  return type == core::GgmlType::kF16 || type == core::GgmlType::kBF16 ||
         type == core::GgmlType::kQ5_K;
}

}  // namespace gufo::models::qwen4exp

#endif
