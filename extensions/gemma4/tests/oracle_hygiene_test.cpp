// F16-140: oracle hygiene renewal -- the A-110 registry's checks.
//   (1) Registry completeness: every pin carries a fixture hash, a
//       byte size, a named backend, the renewal build hash, and a
//       raw-prompt hash of the filed length; ids are unique.
//   (2) Raw-prompt pins: the canonical raw prompts used by the
//       Phase 6-8 comparators (F16-112 class set, target_test set,
//       programmatic snapshot prompts) hash to their registry pins,
//       and the long_conversation fixture file hashes to its pin.
//   (3) Fixture pins from disk: when GUFO_GEMMA4_MODEL /
//       GUFO_GEMMA4_MTP_MODEL name files, their on-disk SHA-256 must
//       equal the registry pin for that file name (skipped, not
//       failed, when the env is unset -- cpu-labelled test).
//   (4) THE DRILL: one deliberate template-wrapped run. The prose
//       prompt is rendered through the real ChatTemplate, the
//       rendered bytes are presented to CheckRawPrompt as if they
//       were the raw prompt, and the registry MUST catch it: a
//       rejection naming the prompt and the template cause. The
//       rendered hash is printed as drill evidence.
//   (5) Negative controls: a one-byte mutation of a raw prompt and
//       a corrupted fixture hash are both rejected by name.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <gufo/ext/sha256.hpp>

#include "chat_template.hpp"
#include "oracle_registry.hpp"
#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
namespace reg = g4::oracle_registry;
using gemma4_test::Require;

namespace {

std::string Sha256Of(std::string_view text) {
  return gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

bool IsHex(std::string_view s, std::size_t n) {
  if (s.size() != n) return false;
  for (const char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

std::string RawPrompt(std::string_view id) {
  if (id == "prose") return "Write one sentence about the sea near Genoa.";
  if (id == "code")
    return "List the first twelve prime numbers, separated by commas.";
  if (id == "long")
    return "Write a paragraph about the history of Genoa's harbour.";
  if (id == "repeat")
    return "Repeat the following paragraph word for word, with nothing "
           "else:\n\n"
           "A harbour town usually begins with a sheltered cove and a handful "
           "of families who fish close to shore. The first boats are small, "
           "pulled up on the beach at night, and the village lives by the "
           "rhythm of the seasons: anchovies in spring, sardines in summer, "
           "storms that keep everyone ashore in winter.";
  if (id == "sky") return "Explain in three sentences why the sky is blue.";
  if (id == "autumn")
    return "Describe an autumn morning in a mountain village.";
  if (id == "lighthouse_lens")
    return "Explain how a lighthouse lens concentrates light.";
  if (id == "lighthouse_keeper")
    return "Write a short story about a lighthouse keeper.";
  if (id == "snapshot_ship90") {
    std::string text;
    for (int i = 0; i < 90; ++i)
      text += "Ship " + std::to_string(i) +
              " left Genoa at dawn carrying salt, wine and letters. ";
    return text;
  }
  if (id == "snapshot_harbour60") {
    std::string text;
    for (int i = 0; i < 60; ++i)
      text += "Harbour " + std::to_string(i) +
              " counted barrels of oil, crates of lemons and coils of rope. ";
    return text;
  }
  return "";
}

void CheckCompleteness() {
  Require(IsHex(reg::kOracleBuildHash, 40), "build hash pin is not a git sha");
  Require(std::string(reg::kOracleBuildHash) ==
              "a3bf17b354645699d91d5b5214f3ad2f7d82c707",
          "registry not renewed at the F16-140 build");
  for (std::size_t i = 0; i < reg::kFixtureRegistry.size(); ++i) {
    const auto& pin = reg::kFixtureRegistry[i];
    Require(IsHex(pin.sha256, 64), std::string("fixture pin hash: ") + pin.id);
    Require(pin.bytes > 0, std::string("fixture pin size: ") + pin.id);
    Require(pin.backend != nullptr && *pin.backend != '\0',
            std::string("fixture pin backend: ") + pin.id);
    for (std::size_t j = i + 1; j < reg::kFixtureRegistry.size(); ++j)
      Require(std::string(pin.id) != reg::kFixtureRegistry[j].id,
              std::string("duplicate fixture pin: ") + pin.id);
  }
  for (const auto& pin : reg::kPromptRegistry) {
    Require(IsHex(pin.sha256, 64), std::string("prompt pin hash: ") + pin.id);
    const std::string raw = RawPrompt(pin.id);
    Require(!raw.empty(), std::string("no canonical raw prompt: ") + pin.id);
    Require(raw.size() == pin.bytes,
            std::string("prompt pin length drifted: ") + pin.id);
  }
  std::printf("ORACLE registry fixtures=%zu prompts=%zu build=%s\n",
              reg::kFixtureRegistry.size(), reg::kPromptRegistry.size(),
              std::string(reg::kOracleBuildHash).c_str());
}

void CheckRawPrompts() {
  for (const auto& pin : reg::kPromptRegistry) {
    const std::string raw = RawPrompt(pin.id);
    const auto verdict = reg::CheckRawPrompt(pin.id, raw);
    Require(!verdict.has_value(),
            verdict.value_or(std::string("raw prompt rejected: ") + pin.id));
    std::printf("ORACLE prompt %s raw_sha256=%s OK\n", pin.id,
                Sha256Of(raw).c_str());
  }
#ifdef GUFO_GEMMA4_FIXTURES
  {
    std::ifstream in(std::string(GUFO_GEMMA4_FIXTURES) +
                         "/long_conversation.txt",
                     std::ios::binary);
    Require(in.good(), "long_conversation.txt is missing");
    const std::string bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    Require(Sha256Of(bytes) == reg::kLongConversationSha256,
            "long_conversation.txt hash != registry pin");
    std::printf("ORACLE prompt long_conversation_file raw_sha256=%s OK\n",
                Sha256Of(bytes).c_str());
  }
#endif
}

void CheckFixtureEnv(const char* env_name) {
  const char* path = std::getenv(env_name);
  if (path == nullptr || *path == '\0') {
    std::printf("ORACLE fixture %s unset (skipped)\n", env_name);
    return;
  }
  const std::string full(path);
  const std::string name = full.substr(full.find_last_of('/') + 1);
  const std::string digest = gufo::crypto::Sha256FileHex(full);
  const auto verdict = reg::CheckFixture(name, digest);
  Require(!verdict.has_value(), verdict.value_or("fixture rejected"));
  std::printf("ORACLE fixture %s sha256=%s OK (env %s)\n", name.c_str(),
              digest.c_str(), env_name);
}

void DrillTemplateWrapped() {
  const std::string raw = RawPrompt("prose");
  gufo::ext::ChatMessage message(gufo::ext::ChatRole::kUser, raw);
  std::string error;
  const auto rendered =
      g4::ChatTemplate::Render(std::span(&message, 1), {}, {}, &error);
  Require(rendered.has_value(), error);
  Require(rendered->text != raw, "drill: rendering did not wrap the prompt");
  Require(reg::LooksTemplateRendered(rendered->text),
          "drill: rendered text carries no template markup");
  const auto verdict = reg::CheckRawPrompt("prose", rendered->text);
  Require(verdict.has_value(),
          "DRILL FAILED: registry accepted a template-rendered prompt as "
          "the raw prose prompt");
  Require(verdict->find("prose") != std::string::npos,
          "drill: rejection does not name the prompt");
  Require(verdict->find("template-rendered") != std::string::npos,
          "drill: rejection does not name the template cause");
  std::printf("ORACLE DRILL CAUGHT template-wrapped prose: "
              "rendered_sha256=%s raw_sha256=%s verdict=\"%s\"\n",
              Sha256Of(rendered->text).c_str(), Sha256Of(raw).c_str(),
              verdict->c_str());
}

void NegativeControls() {
  std::string mutated = RawPrompt("prose");
  mutated.back() = '!';
  Require(reg::CheckRawPrompt("prose", mutated).has_value(),
          "one-byte prompt mutation was accepted");
  const auto* pin =
      reg::FixturePinFor("gemma4-e4b-heretic-housetuned.F16.gguf");
  Require(pin != nullptr, "E4B F16 pin missing");
  std::string bad = pin->sha256;
  bad[0] = bad[0] == 'a' ? 'b' : 'a';
  const auto verdict =
      reg::CheckFixture("gemma4-e4b-heretic-housetuned.F16.gguf", bad);
  Require(verdict.has_value() &&
              verdict->find("gemma4-e4b-heretic-housetuned.F16.gguf") !=
                  std::string::npos,
          "corrupted fixture hash was accepted");
  Require(reg::CheckFixture("no-such-fixture.gguf", bad).has_value(),
          "unregistered fixture was accepted");
  std::printf("ORACLE negative controls OK\n");
}

}  // namespace

int main() {
  return gemma4_test::Run([&] {
    CheckCompleteness();
    CheckRawPrompts();
    CheckFixtureEnv("GUFO_GEMMA4_MODEL");
    CheckFixtureEnv("GUFO_GEMMA4_MTP_MODEL");
    DrillTemplateWrapped();
    NegativeControls();
    std::printf("ORACLE HYGIENE GATE PASS\n");
  });
}
