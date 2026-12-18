// Copyright 2026 Volmarr Wyrd / RuneForgeAI contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Default-construction hardening test (C9-W21): the per-launch device-read
// structs Session::Control and GdnChainWords, and the engine request
// structs DecodeRequest / AdvanceRequest, must come up all-zero (pointers
// null) when default-constructed, matching their neighbouring structs'
// NSDMI style. Each object is default-constructed with placement new over
// a 0xFF-poisoned buffer: without NSDMIs the poison survives in the fields
// (this test fails), with NSDMIs every field is overwritten (it passes).
// The pre-fix reads observe the poison bytes, which is exactly the
// garbage-upload hazard the hardening removes.
//
// Standalone TU: including executor.hpp drags in the HIP/hipblas headers
// and Session::Control is private, reached here through the header's own
// ExecutorTestAccess friend (the pattern of the existing GPU tests), so
// this file is compiled directly rather than registered as a CMake target
// linked against the engine library.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace {
int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}
template <class T>
struct Poisoned {
  alignas(T) unsigned char buffer[sizeof(T)];
  T* Make() {
    std::memset(buffer, 0xFF, sizeof(T));
    return new (buffer) T;
  }
};
}  // namespace

namespace gufo::models::qwen4exp::rocm {
// The friend executor.hpp grants GPU tests (executor.hpp: ExecutorTestAccess).
struct ExecutorTestAccess {
  static void CheckControl() {
    Poisoned<Session::Control> poisoned;
    const auto* control = poisoned.Make();
    Check(control->position == 0, "Control.position zero");
    Check(control->blocks == 0, "Control.blocks zero");
    Check(control->mtp_position == 0, "Control.mtp_position zero");
    Check(control->hidden_row == 0, "Control.hidden_row zero");
    Check(control->mtp_blocks == 0, "Control.mtp_blocks zero");
    Check(control->gdn_keep == 0, "Control.gdn_keep zero");
    Check(control->gdn_chain.conv == 0 && control->gdn_chain.start == 0 &&
              control->gdn_chain.rows == 0 && control->gdn_chain.flush == 0,
          "Control.gdn_chain all-zero");
  }
};
}  // namespace gufo::models::qwen4exp::rocm

int main() {
  using gufo::models::qwen4exp::rocm::GdnChainWords;
  using Session = gufo::models::qwen4exp::Session;

  Poisoned<GdnChainWords> chain_poison;
  const auto* chain = chain_poison.Make();
  Check(chain->conv == 0 && chain->start == 0 && chain->rows == 0 &&
            chain->flush == 0,
        "GdnChainWords default-constructs all-zero");

  gufo::models::qwen4exp::rocm::ExecutorTestAccess::CheckControl();

  Poisoned<Session::DecodeRequest> decode_poison;
  const auto* decode = decode_poison.Make();
  Check(decode->session == nullptr, "DecodeRequest.session null");
  Check(decode->max_tokens == 0, "DecodeRequest.max_tokens zero");
  Check(decode->sampler == nullptr, "DecodeRequest.sampler null");
  Check(decode->result == nullptr, "DecodeRequest.result null");
  Check(decode->stop_at_eos, "DecodeRequest.stop_at_eos stays true");
  Check(decode->outcome == nullptr, "DecodeRequest.outcome null");

  Poisoned<Session::AdvanceRequest> advance_poison;
  const auto* advance = advance_poison.Make();
  Check(advance->session == nullptr, "AdvanceRequest.session null");
  Check(advance->token == 0, "AdvanceRequest.token zero");
  Check(advance->outcome == nullptr, "AdvanceRequest.outcome null");

  if (failures == 0) std::cout << "qwen4exp_control_init_test: PASS\n";
  return failures == 0 ? 0 : 1;
}
