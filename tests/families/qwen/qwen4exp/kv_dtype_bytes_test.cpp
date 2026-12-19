// KV-03 (MC6 M4) -- W07 section 7 fit-interaction cases, device form,
// on the real Heretic Q8_0 GGUF (env GUFO_QWEN4_GGUF):
//  1. SessionBytes orders q4_0 < q8_0 < fp16 (and DemandMappedBytes
//     follows the same ordering);
//  2. the no-dtype SessionBytes/DemandMappedBytes overloads are
//     BYTE-IDENTICAL to the kFp16 overloads -- existing figures stay
//     fp16 numbers;
//  3. ProbeKvDtypeSupport() truthfully returns {fp16 only} on this
//     build (no quantized attention kernel is registered);
//  4. CreateSession with an unsupported dtype (kQ8_0) fails and
//     creates NO session -- never a substituted fp16 session;
//  5. CreateSession with kFp16 returns a session whose kv_dtype()
//     stamp reads back kFp16 (executed dtype == stamp).
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {
int g_checks = 0;
void Require(bool c, const std::string& m) {
  ++g_checks;
  if (!c) throw std::runtime_error("FAIL: " + m);
}
}  // namespace

int main() {
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) {
    std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n";
    std::cout << "qwen4exp_kv_dtype_bytes_test: 0 checks passed\n";
    return 0;
  }
  try {
    using namespace gufo::models;
    using gufo::mem::KvDtype;
    std::string err;
    constexpr std::uint32_t kCtx = 8192;
    qwen4exp::ModelOptions options;
    options.traits = &qwen4_35b_a3b::Traits();
    options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
    options.max_context = kCtx;
    auto model = qwen4exp::Model::Load(path, options, &err);
    Require(model != nullptr, "Model::Load: " + err);
    const auto mode = gufo::core::SessionMode::kAutoregressive;

    // Case 1 + 2: dtype-priced ledger numbers.
    const std::size_t f16 = model->SessionBytes(mode, kCtx, KvDtype::kFp16);
    const std::size_t q8 = model->SessionBytes(mode, kCtx, KvDtype::kQ8_0);
    const std::size_t q4 = model->SessionBytes(mode, kCtx, KvDtype::kQ4_0);
    std::cout << "session_bytes fp16=" << f16 << " q8_0=" << q8
              << " q4_0=" << q4 << '\n';
    Require(q4 < q8 && q8 < f16, "SessionBytes orders q4_0 < q8_0 < fp16");
    Require(model->SessionBytes(mode, kCtx) == f16,
            "no-dtype SessionBytes is byte-identical to kFp16");
    const std::size_t d_f16 =
        model->DemandMappedBytes(mode, kCtx, KvDtype::kFp16);
    const std::size_t d_q8 =
        model->DemandMappedBytes(mode, kCtx, KvDtype::kQ8_0);
    const std::size_t d_q4 =
        model->DemandMappedBytes(mode, kCtx, KvDtype::kQ4_0);
    std::cout << "demand_mapped_bytes fp16=" << d_f16 << " q8_0=" << d_q8
              << " q4_0=" << d_q4 << '\n';
    Require(d_q4 < d_q8 && d_q8 < d_f16,
            "DemandMappedBytes orders q4_0 < q8_0 < fp16");
    Require(model->DemandMappedBytes(mode, kCtx) == d_f16,
            "no-dtype DemandMappedBytes is byte-identical to kFp16");

    // Case 3: the support probe tells the truth about this build.
    const auto support = model->ProbeKvDtypeSupport();
    Require(support.fp16 && !support.q8_0 && !support.q4_0,
            "probe returns {fp16 only}");

    // Case 4: unsupported dtype => refusal and NO session.
    std::string serr;
    auto refused = model->CreateSession(mode, kCtx, KvDtype::kQ8_0, &serr);
    Require(refused == nullptr,
            "CreateSession(kQ8_0) refuses under the fp16-only probe");
    std::cout << "create_session_q8_0_error=" << serr << '\n';
    Require(!serr.empty(), "refusal names the problem");

    // Case 5: the fp16 session carries its stamp.
    auto session = model->CreateSession(mode, kCtx, KvDtype::kFp16, &serr);
    Require(session != nullptr, "CreateSession(kFp16): " + serr);
    Require(session->kv_dtype() == KvDtype::kFp16,
            "session stamp reads back kFp16");

    std::cout << "qwen4exp_kv_dtype_bytes_test: " << g_checks
              << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
