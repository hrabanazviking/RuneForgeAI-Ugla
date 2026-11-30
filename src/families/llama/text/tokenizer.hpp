#ifndef GUFO_FAMILIES_LLAMA_TEXT_TOKENIZER_HPP_
#define GUFO_FAMILIES_LLAMA_TEXT_TOKENIZER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gufo::core {
class GgufReader;
}

namespace gufo::llama_text {

/// GPT2 byte-level BPE tokenizer for the llama family, pre-tokenizer
/// "smollm" (slice F4, stage 3). Vocab + merges come from the GGUF
/// file itself; parity is proven against llama.cpp /tokenize on the
/// same files (llama_tokenizer_test corpus: chat-template text, code,
/// punctuation runs, unicode, byte-fallback, long words).
///
/// smollm pre-tokenization (llama.cpp LLAMA_VOCAB_PRE_TYPE_SMOLLM):
/// the ordered regex pair is `\p{N}` first (numbers split ONE digit
/// per fragment), then
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`.
class LlamaTokenizer {
public:
  [[nodiscard]] static std::unique_ptr<LlamaTokenizer> CreateFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Encodes text. Special (control) token strings in the text are
  /// matched literally, longest first, when parse_special is true.
  /// BOS/EOS are NOT added implicitly (the pinned files set
  /// add_bos_token=false); callers add them explicitly when wanted.
  [[nodiscard]] std::vector<std::uint32_t> Encode(
      std::string_view text, bool parse_special = true) const;

  [[nodiscard]] std::string Decode(
      std::span<const std::uint32_t> tokens) const;

  [[nodiscard]] std::string_view TokenString(std::uint32_t id) const noexcept;
  [[nodiscard]] std::size_t VocabSize() const noexcept {
    return id_to_token_.size();
  }
  [[nodiscard]] std::uint32_t BosId() const noexcept { return bos_id_; }
  [[nodiscard]] std::uint32_t EosId() const noexcept { return eos_id_; }
  [[nodiscard]] bool IsSpecial(std::uint32_t id) const noexcept;
  [[nodiscard]] const std::string& ChatTemplate() const noexcept {
    return chat_template_;
  }

  /// True when the loaded file's tokenizer is tekken (Mistral).
  [[nodiscard]] bool IsTekken() const noexcept { return tekken_; }

  /// Renders the file's own chat template (the pinned SmolLM2 ChatML
  /// shape: optional default system block, per-message im_start
  /// blocks, optional generation prompt). Refuses (empty + error)
  /// when the loaded template is not that shape -- never renders a
  /// different template approximately.
  [[nodiscard]] std::string RenderChat(
      const std::vector<std::pair<std::string, std::string>>& messages,
      bool add_generation_prompt, std::string* error_msg = nullptr) const;

private:
  struct PairHash {
    std::size_t operator()(
        const std::pair<std::uint32_t, std::uint32_t>& p) const noexcept {
      return (static_cast<std::size_t>(p.first) << 32) ^ p.second;
    }
  };
  std::vector<std::uint32_t> BpeFragment(std::string_view fragment) const;
  std::string RenderChatMistral(
      const std::vector<std::pair<std::string, std::string>>& messages,
      bool add_generation_prompt, std::string* error_msg) const;
  bool tekken_{false};  ///< tokenizer.ggml.pre == "tekken" (slice M1)

  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, std::uint32_t> token_to_id_;
  std::unordered_map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t,
                     PairHash>
      merge_rank_;
  std::vector<char> is_special_;
  std::vector<std::pair<std::string, std::uint32_t>> specials_by_len_;
  std::uint32_t bos_id_ = 0;
  std::uint32_t eos_id_ = 0;
  std::string chat_template_;
};

}  // namespace gufo::llama_text

#endif  // GUFO_FAMILIES_LLAMA_TEXT_TOKENIZER_HPP_
