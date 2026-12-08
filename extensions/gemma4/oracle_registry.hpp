// F16-140: oracle hygiene renewal -- the A-110 oracle pin registry,
// renewed for every fixture used by the F16 roadmap.
//
// A-110 (house grading method, RESEARCH_AND_KNOWLEDGE K10): no row is
// judged without model_sha256 + oracle_backend + oracle_build_hash +
// prompt_hash, where prompt_hash is the SHA-256 of the RAW prompt
// bytes. A template-rendered prompt presented as a raw prompt is a
// comparator artifact -- that failure mode recurred 3x before this
// registry existed, which is why the drill in
// tests/oracle_hygiene_test.cpp renders a prompt through the chat
// template and requires this registry's checks to catch it.
//
// Renewal (F16-140, 2026-12-08): every fixture pin below was
// re-computed on purpleraider (sha256sum, on-device) at the renewal
// build; the build hash is Ugla main a3bf17b3, the base of the
// F16-138/F16-139 slices and of this one. Pins that also appear in
// FIXTURES.md (F16-003) agree with it byte-for-byte; where a fixture
// is a symlink into the vault, the pin is the target file's hash and
// size. Fixtures are identified by file name (the registry key a
// comparator actually has in hand when it loads a model).
//
// The registry's checks:
//  - FixturePinFor(name): the pin a comparator must cite.
//  - CheckFixture(name, sha256): nullopt iff the presented hash is
//    the pinned one; otherwise a rejection naming the fixture.
//  - CheckRawPrompt(id, raw_bytes): nullopt iff SHA-256(raw_bytes)
//    is the pinned raw-prompt hash; otherwise a rejection naming
//    the prompt. Template-rendered bytes fail here by construction,
//    and LooksTemplateRendered() names the usual cause directly.
#ifndef GUFO_MODELS_GEMMA4_ORACLE_REGISTRY_HPP_
#define GUFO_MODELS_GEMMA4_ORACLE_REGISTRY_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <gufo/ext/sha256.hpp>

namespace gufo::models::gemma4::oracle_registry {

inline constexpr std::string_view kOracleBuildHash =
    "a3bf17b354645699d91d5b5214f3ad2f7d82c707";
inline constexpr std::string_view kOracleRenewalSlice = "F16-140";

struct FixturePin {
  const char* id;
  const char* sha256;
  std::uint64_t bytes;
  const char* backend;
};

inline constexpr std::array<FixturePin, 22> kFixtureRegistry = {{
    {"gemma4-e4b-heretic-housetuned.F16.gguf",
     "b1945ca2bf4b1855059ddf761e435379b165463edc0028d529674132e18bf8f3",
     14942970048ULL, "scalar-reference+hip-executor"},
    {"gemma4-e4b-heretic-housetuned.Q8_0.gguf",
     "dad677cd492c0888d9a15f52a67b2e5a7a57e88805bdbac2b3d3e33523fc351e",
     7972724928ULL, "scalar-reference+hip-executor"},
    {"gemma4-e4b-heretic-housetuned.Q4_K_M.gguf",
     "1851c85562830bb01cb8cf6109bc26475cab9eb13ac69180c80394449a829372",
     5302272192ULL, "scalar-reference+hip-executor"},
    {"gemma4-e4b-heretic-housetuned.Q5_K_M.gguf",
     "4d83e4ee912a9fa3a90c9f1108610087e354a4781dd2fb19a1cfe2c3f8aa4087",
     5723996352ULL, "hip-executor"},
    {"gemma4-e4b-heretic-housetuned.Q6_K.gguf",
     "9c9d64d98ea437f79e0e976e21ec6197b0d1c928415df174640aa66c3dc4cffe",
     6172078272ULL, "hip-executor"},
    {"mtp-gemma-4-E4B-it.Q8_0.gguf",
     "b6a723115efa510d3b3215db1e26790dae84cd08c2134a764f3d194f1f0c3376",
     98653248ULL, "hip-executor (MTP drafter)"},
    {"gemma-4-26B-A4B-it-heretic.Q8_0.gguf",
     "1f2e89b8382fd2182ef3a7e15a5cf272722f767a8a08a58dd69ae36c52edbf1c",
     26859855008ULL, "scalar-reference+hip-executor"},
    {"mtp-gemma-4-26B-A4B-it.gguf",
     "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b",
     461766816ULL, "hip-executor (MTP drafter)"},
    {"mmproj-gemma-4-E4B-it.BF16.gguf",
     "ee01cba03fd9c71ea2ea722225d24a84f72e7197714367e550ef705ef8851bc6",
     991552320ULL, "hip-executor (vision encoder)"},
    {"mmproj-gemma-4-26B-A4B-it.BF16.gguf",
     "41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d",
     1194828256ULL, "hip-executor (vision encoder)"},
    {"gemma-4-E4B-it-ultra-uncensored-heretic.Q8_0.gguf",
     "9901800b396bb9cc33677f3681016cf7d5ed4a6d319de686a9e5357e8365707c",
     8031236672ULL, "hip-executor"},
    {"stories260K.F16.gguf",
     "57a81ed1c8b032ba29319eae80c3e568dbb5a16ce665a09da1a0efe2e4eb69e3",
     601248ULL, "cpu-f32-oracle"},
    {"synth512.F32.gguf",
     "3d699c2a61f27aaf479e0e5df8d82d090d542e05ffa18990ee3c9f21d562174c",
     23091520ULL, "cpu-f32-oracle"},
    {"zen-4b.i1-IQ3_XXS.gguf",
     "1a6786f22a3cd430371200ef616d939aec329be5e33f110774aec75e549eccc3",
     1670188736ULL, "cpu-f32-oracle"},
    {"zen-4b.i1-IQ1_S.gguf",
     "ca06b6096738974d60eb2824727806c2cd86d60faf6be443044c6aebce3ba413",
     1055256256ULL, "cpu-f32-oracle"},
    {"zen-4b.i1-IQ2_S.gguf",
     "b0042f5a995669f3687cb5768fcd6ac4c9d4cdf917485f18c553fdadf050a7d6",
     1417301696ULL, "cpu-f32-oracle"},
    {"zen-4b.i1-IQ2_XS.gguf",
     "e79ead408b6320ca17ca882fc96a41a34d0e8303b06300ad098009357d6b006c",
     1354100416ULL, "cpu-f32-oracle"},
    {"zen-4b.i1-IQ2_M.gguf",
     "d5ba2657a99a43003129edd983f76360f5072691d84b73e742d08bb3619f76b1",
     1512984256ULL, "cpu-f32-oracle"},
    {"zen.F32ref.gguf",
     "68c0c721751100a5c6f858ecf7f236717e948ed7271ff2c46625c57463f900f0",
     16095829696ULL, "cpu-f32-oracle (the oracle itself)"},
    {"Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
     "9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8",
     2147023008ULL, "hip-executor"},
    {"SmolLM2-1.7B-Instruct-heretic.i1-IQ2_M.gguf",
     "71b43b8bdfa92496df78834484393ade3199d8ec0c74a38849a593a27cddad9d",
     614815872ULL, "hip-executor"},
    {"SmolLM2-1.7B-Instruct-heretic.i1-IQ1_S.gguf",
     "ba83f02cffb22ff1d7f93d57b4276d187e8159f3e54e2154fc03ca2864e16559",
     412309632ULL, "hip-executor"},
}};

struct PromptPin {
  const char* id;
  const char* sha256;
  std::size_t bytes;
};

inline constexpr std::array<PromptPin, 10> kPromptRegistry = {{
    {"prose", "d70479d114c9884ba8edb20a64e0ffa975a91fc8cd9767345be4dd4fe27c8c81", 44},
    {"code", "3b2dc31b7a2a0dc7076daabe300048b09e84996665705b069af48bacbbdcb056", 57},
    {"long", "5c3933e2342570cf5f0ddc4696937fec089106e417f617aae1ae1fd611206307", 55},
    {"repeat", "d9fe111e811c4d6bb57eedca7204ce58118c06d9c43e1650e18bc6fa1fbb5013", 365},
    {"sky", "9a169ac53038e080b2dc6a223da8b26720efb53b13cd0aaff691ac2219712ba3", 47},
    {"autumn", "c1dd75ebf8b6f715bdeccad4300a0d084eb073f904313eeae7c48e04ab2ff4b1", 49},
    {"lighthouse_lens", "167038b28a49f4a0b114636f839886828c9ea598f02de962275262d5e12c6094", 49},
    {"lighthouse_keeper", "2bc0c6ec2bbfaf2988c3e8bc29317088ac33404b32c5f90a87ee8c10344b17d7", 46},
    {"snapshot_ship90", "7f15d387565bfebe1e0523b961a2eb31773f73a510e0182ca4dc2a9faf5798f2", 5390},
    {"snapshot_harbour60", "fceee60ff206b67ab1a7eddb4bf2a0bb135ad5cf87ae4d94e9a086915cf52866", 4250},
}};

inline constexpr std::string_view kLongConversationSha256 =
    "430e9c72882712f55d8655d41dafdeb873afb80b006360966af1471c5dfe2e52";

inline const FixturePin* FixturePinFor(std::string_view file_name) {
  for (const auto& pin : kFixtureRegistry) {
    if (file_name == pin.id) return &pin;
  }
  return nullptr;
}

inline const PromptPin* PromptPinFor(std::string_view id) {
  for (const auto& pin : kPromptRegistry) {
    if (id == pin.id) return &pin;
  }
  return nullptr;
}

inline std::optional<std::string> CheckFixture(std::string_view file_name,
                                               std::string_view sha256) {
  const auto* pin = FixturePinFor(file_name);
  if (pin == nullptr) {
    return std::string("oracle registry: no pin for fixture ") +
           std::string(file_name) + " (unregistered fixture)";
  }
  if (sha256 != pin->sha256) {
    return std::string("oracle registry: fixture ") + std::string(file_name) +
           " sha256 " + std::string(sha256) + " != pinned " + pin->sha256 +
           " (stale or wrong fixture; re-pin before judging)";
  }
  return std::nullopt;
}

inline bool LooksTemplateRendered(std::string_view bytes) {
  for (const std::string_view marker :
       {"<start_of_turn>", "<end_of_turn>", "<|turn>", "<|channel>",
        "<start_of_image>"}) {
    if (bytes.find(marker) != std::string_view::npos) return true;
  }
  return false;
}

inline std::optional<std::string> CheckRawPrompt(
    std::string_view id, std::span<const std::uint8_t> raw_bytes) {
  const auto* pin = PromptPinFor(id);
  if (pin == nullptr) {
    return std::string("oracle registry: no pin for prompt ") +
           std::string(id) + " (unregistered prompt)";
  }
  const std::string digest = gufo::crypto::Sha256Hex(raw_bytes);
  if (digest == pin->sha256) return std::nullopt;
  std::string why = std::string("oracle registry: prompt ") +
                    std::string(id) + " raw sha256 " + digest +
                    " != pinned " + pin->sha256;
  if (LooksTemplateRendered(std::string_view(
          reinterpret_cast<const char*>(raw_bytes.data()),
          raw_bytes.size()))) {
    why += " (template-rendered prompt presented as raw: comparator "
           "artifact, A-110)";
  }
  return why;
}

inline std::optional<std::string> CheckRawPrompt(std::string_view id,
                                                 std::string_view raw) {
  return CheckRawPrompt(
      id, std::span<const std::uint8_t>(
              reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size()));
}

}  // namespace gufo::models::gemma4::oracle_registry

#endif  // GUFO_MODELS_GEMMA4_ORACLE_REGISTRY_HPP_
