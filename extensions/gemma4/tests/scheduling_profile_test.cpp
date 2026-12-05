#include "scheduling_profile.hpp"

#include <cstddef>

#include "tests/check.hpp"

namespace g4 = gufo::models::gemma4;
using gemma4_test::Require;

namespace {

void CheckProfile() {
  // The host rejects a runner at load when any field is zero (S1).
  const auto wide = g4::GemmaSchedulingProfile(131072);
  Require(wide.pass_tokens == 256, "pass tokens beside decoders");
  Require(wide.max_layer_groups == 1, "pass runs unsplit: no prefill yield");
  Require(wide.max_yield_decode_width == 8, "decode width = session width");
  // A context shorter than one pass still yields a loadable profile.
  const auto narrow = g4::GemmaSchedulingProfile(128);
  Require(narrow.pass_tokens == 128, "pass tokens clamp to the context");
  Require(narrow.max_layer_groups >= 1 && narrow.max_yield_decode_width >= 1,
          "no zero field at any context");
}

}  // namespace

int main() { return gemma4_test::Run(CheckProfile); }
