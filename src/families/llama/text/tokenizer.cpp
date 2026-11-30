#include "src/families/llama/text/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

#include "src/core/gguf_reader.hpp"

namespace gufo::llama_text {
namespace {

struct Cp {
  std::uint32_t value;
  std::size_t offset;
  std::size_t length;
};

std::vector<Cp> DecodeUtf8(std::string_view text) {
  std::vector<Cp> out;
  std::size_t i = 0;
  while (i < text.size()) {
    UChar32 c = 0;
    const std::size_t start = i;
    int32_t idx = static_cast<int32_t>(i);
    U8_NEXT(text.data(), idx, static_cast<int32_t>(text.size()), c);
    if (c < 0) c = 0xFFFD;
    i = static_cast<std::size_t>(idx);
    out.push_back({static_cast<std::uint32_t>(c), start, i - start});
  }
  return out;
}

void AppendUtf8(std::uint32_t cp, std::string& out) {
  char buf[4];
  int32_t idx = 0;
  U8_APPEND_UNSAFE(buf, idx, static_cast<UChar32>(cp));
  out.append(buf, static_cast<std::size_t>(idx));
}

bool IsLetter(std::uint32_t cp) {
  const auto t = u_charType(static_cast<UChar32>(cp));
  return t == U_UPPERCASE_LETTER || t == U_LOWERCASE_LETTER ||
         t == U_TITLECASE_LETTER || t == U_MODIFIER_LETTER ||
         t == U_OTHER_LETTER;
}
bool IsNumber(std::uint32_t cp) {
  const auto t = u_charType(static_cast<UChar32>(cp));
  return t == U_DECIMAL_DIGIT_NUMBER || t == U_LETTER_NUMBER ||
         t == U_OTHER_NUMBER;
}
bool IsSpace(std::uint32_t cp) { return u_isUWhiteSpace(static_cast<UChar32>(cp)); }

// GPT2 byte <-> unicode map (the standard bytes_to_unicode table):
// printable bytes map to themselves, the rest to 256 + n in order.
const std::array<std::uint32_t, 256>& ByteToCp() {
  static const std::array<std::uint32_t, 256> table = [] {
    std::array<std::uint32_t, 256> t{};
    std::array<bool, 256> direct{};
    auto mark = [&](std::uint32_t a, std::uint32_t b) {
      for (std::uint32_t c = a; c <= b; ++c) direct[c] = true;
    };
    mark('!', '~');
    mark(0xA1, 0xAC);
    mark(0xAE, 0xFF);
    std::uint32_t n = 0;
    for (std::uint32_t b = 0; b < 256; ++b) {
      if (direct[b]) {
        t[b] = b;
      } else {
        t[b] = 256 + n++;
      }
    }
    return t;
  }();
  return table;
}

const std::unordered_map<std::uint32_t, std::uint8_t>& CpToByte() {
  static const std::unordered_map<std::uint32_t, std::uint8_t> m = [] {
    std::unordered_map<std::uint32_t, std::uint8_t> out;
    for (std::uint32_t b = 0; b < 256; ++b) out[ByteToCp()[b]] = static_cast<std::uint8_t>(b);
    return out;
  }();
  return m;
}

std::string BytesToUnicodeString(std::string_view bytes) {
  std::string out;
  for (char ch : bytes) {
    AppendUtf8(ByteToCp()[static_cast<std::uint8_t>(ch)], out);
  }
  return out;
}

// Splits text into smollm pre-tokenizer fragments (byte ranges).
std::vector<std::pair<std::size_t, std::size_t>> PreTokenize(
    std::string_view text, const std::vector<Cp>& cps) {
  std::vector<std::pair<std::size_t, std::size_t>> frags;
  const std::size_t n = cps.size();
  std::size_t i = 0;
  auto frag = [&](std::size_t begin_cp, std::size_t end_cp) {
    const std::size_t b = cps[begin_cp].offset;
    const std::size_t e = (end_cp < n) ? cps[end_cp].offset : text.size();
    frags.emplace_back(b, e - b);
  };
  while (i < n) {
    const std::uint32_t c = cps[i].value;
    // Regex 1 (tried first): \p{N} -- exactly one number codepoint.
    if (IsNumber(c)) {
      frag(i, i + 1);
      ++i;
      continue;
    }
    // Regex 2 alternatives, in order.
    // (a) contractions 's 't 're 've 'm 'll 'd (case-sensitive, as the
    // llama.cpp regex set spells them).
    if (c == '\'') {
      static constexpr std::string_view kContr[] = {"'s", "'t", "'re", "'ve",
                                                    "'m", "'ll", "'d"};
      bool matched = false;
      for (std::string_view k : kContr) {
        const std::size_t bytes = text.size();
        const std::size_t off = cps[i].offset;
        if (off + k.size() <= bytes &&
            text.compare(off, k.size(), k) == 0) {
          // Consume the codepoints the contraction spans.
          std::size_t j = i;
          std::size_t covered = 0;
          while (j < n && covered < k.size()) {
            covered += cps[j].length;
            ++j;
          }
          frag(i, j);
          i = j;
          matched = true;
          break;
        }
      }
      if (matched) continue;
    }
    // (b) optional single space + letters+
    {
      std::size_t j = i;
      if (cps[j].value == ' ' && j + 1 < n && IsLetter(cps[j + 1].value)) ++j;
      if (IsLetter(cps[j].value)) {
        while (j < n && IsLetter(cps[j].value)) ++j;
        frag(i, j);
        i = j;
        continue;
      }
    }
    // (c) optional single space + numbers+ (unreachable for a leading
    // digit -- regex 1 took it -- but live after a space).
    {
      std::size_t j = i;
      if (cps[j].value == ' ' && j + 1 < n && IsNumber(cps[j + 1].value)) ++j;
      if (IsNumber(cps[j].value)) {
        while (j < n && IsNumber(cps[j].value)) ++j;
        frag(i, j);
        i = j;
        continue;
      }
    }
    // (d) optional single space + run of non-space non-letter non-number.
    {
      std::size_t j = i;
      if (cps[j].value == ' ' && j + 1 < n && !IsSpace(cps[j + 1].value) &&
          !IsLetter(cps[j + 1].value) && !IsNumber(cps[j + 1].value))
        ++j;
      if (!IsSpace(cps[j].value) && !IsLetter(cps[j].value) &&
          !IsNumber(cps[j].value)) {
        while (j < n && !IsSpace(cps[j].value) && !IsLetter(cps[j].value) &&
               !IsNumber(cps[j].value))
          ++j;
        frag(i, j);
        i = j;
        continue;
      }
    }
    // (e) \s+(?!\S): a whitespace run NOT followed by non-whitespace
    // keeps its last codepoint for the next fragment; a run at end of
    // text is taken whole.
    if (IsSpace(c)) {
      std::size_t j = i;
      while (j < n && IsSpace(cps[j].value)) ++j;
      if (j < n && j > i + 1) {
        frag(i, j - 1);
        i = j - 1;
      } else {
        frag(i, j);
        i = j;
      }
      continue;
    }
    // Fallback: single codepoint (keeps the splitter total).
    frag(i, i + 1);
    ++i;
  }
  return frags;
}

}  // namespace

std::unique_ptr<LlamaTokenizer> LlamaTokenizer::CreateFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  auto fail = [&](const std::string& m) {
    if (error_msg) *error_msg = m;
    return std::unique_ptr<LlamaTokenizer>{};
  };
  const std::string model(
      reader.GetMetadataString("tokenizer.ggml.model").value_or(""));
  const std::string pre(
      reader.GetMetadataString("tokenizer.ggml.pre").value_or(""));
  if (model != "gpt2")
    return fail("llama tokenizer: unsupported tokenizer.ggml.model '" + model +
                "' (gpt2 only)");
  if (pre != "smollm")
    return fail("llama tokenizer: unsupported tokenizer.ggml.pre '" + pre +
                "' (smollm only; other pre-tokenizers are separate slices)");
  auto tok = std::make_unique<LlamaTokenizer>();
  const auto tokens = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  if (tokens.empty()) return fail("llama tokenizer: no tokenizer.ggml.tokens");
  tok->id_to_token_.reserve(tokens.size());
  for (auto t : tokens) {
    tok->token_to_id_.emplace(std::string(t),
                              static_cast<std::uint32_t>(tok->id_to_token_.size()));
    tok->id_to_token_.emplace_back(t);
  }
  // Token types: 3 (control) and 4 (user-defined) are special.
  tok->is_special_.assign(tokens.size(), 0);
  if (const auto* tv = reader.FindMetadata("tokenizer.ggml.token_type")) {
    if (const auto* arr = std::get_if<std::vector<std::int64_t>>(&tv->value)) {
      const std::size_t m = std::min(arr->size(), tokens.size());
      for (std::size_t i = 0; i < m; ++i) {
        if ((*arr)[i] == 3 || (*arr)[i] == 4) tok->is_special_[i] = 1;
      }
    }
  }
  for (std::uint32_t id = 0; id < tok->id_to_token_.size(); ++id) {
    if (tok->is_special_[id] && !tok->id_to_token_[id].empty()) {
      tok->specials_by_len_.emplace_back(tok->id_to_token_[id], id);
    }
  }
  std::sort(tok->specials_by_len_.begin(), tok->specials_by_len_.end(),
            [](const auto& a, const auto& b) {
              return a.first.size() > b.first.size();
            });
  const auto merges = reader.GetMetadataStringArray("tokenizer.ggml.merges");
  std::uint32_t rank = 0;
  for (auto merge : merges) {
    const std::size_t sp = merge.find(' ');
    if (sp == std::string_view::npos) continue;
    const auto a = tok->token_to_id_.find(std::string(merge.substr(0, sp)));
    const auto b = tok->token_to_id_.find(std::string(merge.substr(sp + 1)));
    if (a == tok->token_to_id_.end() || b == tok->token_to_id_.end()) {
      ++rank;
      continue;
    }
    const std::string joined =
        std::string(merge.substr(0, sp)) + std::string(merge.substr(sp + 1));
    const auto t = tok->token_to_id_.find(joined);
    if (t != tok->token_to_id_.end()) {
      tok->merge_rank_.emplace(std::make_pair(a->second, b->second), rank);
    }
    ++rank;
  }
  tok->bos_id_ = reader.GetMetadataUint32("tokenizer.ggml.bos_token_id").value_or(0);
  tok->eos_id_ = reader.GetMetadataUint32("tokenizer.ggml.eos_token_id").value_or(0);
  tok->chat_template_ = std::string(
      reader.GetMetadataString("tokenizer.chat_template").value_or(""));
  return tok;
}

std::vector<std::uint32_t> LlamaTokenizer::BpeFragment(
    std::string_view fragment) const {
  // Byte-map the fragment, split into per-codepoint symbols, then
  // merge by rank until no ranked pair remains.
  const std::string mapped = BytesToUnicodeString(fragment);
  const std::vector<Cp> cps = DecodeUtf8(mapped);
  std::vector<std::uint32_t> symbols;
  symbols.reserve(cps.size());
  for (const Cp& cp : cps) {
    const std::string sym = mapped.substr(cp.offset, cp.length);
    const auto it = token_to_id_.find(sym);
    if (it == token_to_id_.end()) return {};  // unencodable fragment
    symbols.push_back(it->second);
  }
  while (symbols.size() > 1) {
    std::uint32_t best_rank = UINT32_MAX;
    std::size_t best_pos = 0;
    for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
      const auto it = merge_rank_.find({symbols[i], symbols[i + 1]});
      if (it != merge_rank_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_pos = i;
      }
    }
    if (best_rank == UINT32_MAX) break;
    const std::string joined = id_to_token_[symbols[best_pos]] +
                               id_to_token_[symbols[best_pos + 1]];
    const auto t = token_to_id_.find(joined);
    if (t == token_to_id_.end()) break;
    symbols[best_pos] = t->second;
    symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_pos) + 1);
  }
  return symbols;
}

std::vector<std::uint32_t> LlamaTokenizer::Encode(std::string_view text,
                                                  bool parse_special) const {
  std::vector<std::uint32_t> out;
  std::size_t cursor = 0;
  auto encode_plain = [&](std::string_view plain) {
    const std::vector<Cp> cps = DecodeUtf8(plain);
    for (const auto& [off, len] : PreTokenize(plain, cps)) {
      const auto ids = BpeFragment(plain.substr(off, len));
      out.insert(out.end(), ids.begin(), ids.end());
    }
  };
  while (cursor < text.size()) {
    std::size_t best_pos = std::string_view::npos;
    std::uint32_t best_id = 0;
    std::size_t best_len = 0;
    if (parse_special) {
      for (const auto& [s, id] : specials_by_len_) {
        const std::size_t pos = text.find(s, cursor);
        if (pos != std::string_view::npos &&
            (best_pos == std::string_view::npos || pos < best_pos ||
             (pos == best_pos && s.size() > best_len))) {
          best_pos = pos;
          best_id = id;
          best_len = s.size();
        }
      }
    }
    if (best_pos == std::string_view::npos) {
      encode_plain(text.substr(cursor));
      break;
    }
    if (best_pos > cursor) encode_plain(text.substr(cursor, best_pos - cursor));
    out.push_back(best_id);
    cursor = best_pos + best_len;
  }
  return out;
}

std::string LlamaTokenizer::Decode(
    std::span<const std::uint32_t> tokens) const {
  std::string out;
  for (std::uint32_t id : tokens) {
    if (id >= id_to_token_.size()) continue;
    const std::string& piece = id_to_token_[id];
    if (is_special_[id]) {
      out += piece;
      continue;
    }
    for (const Cp& cp : DecodeUtf8(piece)) {
      const auto it = CpToByte().find(cp.value);
      if (it != CpToByte().end()) {
        out.push_back(static_cast<char>(it->second));
      } else {
        out.append(piece, cp.offset, cp.length);
      }
    }
  }
  return out;
}

std::string_view LlamaTokenizer::TokenString(std::uint32_t id) const noexcept {
  return id < id_to_token_.size() ? std::string_view(id_to_token_[id]) : "";
}

bool LlamaTokenizer::IsSpecial(std::uint32_t id) const noexcept {
  return id < is_special_.size() && is_special_[id] != 0;
}

std::string LlamaTokenizer::RenderChat(
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool add_generation_prompt, std::string* error_msg) const {
  // The pinned template's shape (verified byte-wise against the
  // file's tokenizer.chat_template in llama_tokenizer_test):
  //   [if first message is not system: default system block]
  //   per message: <|im_start|>{role}\n{content}<|im_end|>\n
  //   [if add_generation_prompt: <|im_start|>assistant\n]
  if (chat_template_.find("<|im_start|>") == std::string::npos ||
      chat_template_.find("add_generation_prompt") == std::string::npos) {
    if (error_msg)
      *error_msg = "llama chat: file's chat template is not the pinned "
                   "ChatML shape; refusing to render it approximately";
    return {};
  }
  std::string out;
  if (!messages.empty() && messages.front().first != "system") {
    out += "<|im_start|>system\nYou are a helpful AI assistant named "
           "SmolLM, trained by Hugging Face<|im_end|>\n";
  }
  for (const auto& [role, content] : messages) {
    out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
  }
  if (add_generation_prompt) out += "<|im_start|>assistant\n";
  return out;
}

}  // namespace gufo::llama_text
