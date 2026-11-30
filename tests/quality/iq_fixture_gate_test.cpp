// T2 IQ fixture gate: loads the A-046-style IQ fixture corpus (tests/fixtures/iq)
// through Gufo's GGUF reader and grades Gufo's CPU dequant path
// (gufo::quant::DequantizeRow) on every row of every quantized tensor.
//
// Default mode (ctest): structural + dequant-sanity gate over the fixture
// files named on the command line. Every quantized row must dequantize
// successfully to finite values; synth512 fixtures must contain genuine
// tensors of the rung type named in the file name (histogram discipline:
// presence is proven from the parsed header, never assumed from the name).
//
// Parity mode (--parity quant.gguf ref-f32.gguf [more pairs...]): compares
// Gufo's dequantized values element-for-element against a reference GGUF
// produced by llama.cpp's own F32 conversion of the same file (ggml's
// dequantize_row_* applied by llama-quantize). This is the dequant-oracle
// grade for the verdict classes in the T2 gate record: a file whose IQ
// tensors dequantize to the reference within tolerance is FAITHFUL at the
// CPU dequant surface; token exactness is never demanded at generation
// level for the IQ1 class (ggml's own CPU and CUDA IQ1_S kernels disagree).
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace {

int g_failures = 0;

void Fail(std::string_view what) {
  std::cerr << "FAIL: " << what << '\n';
  ++g_failures;
}

bool IsQuantized(gufo::core::GgmlType t) {
  return gufo::quant::QuantizedBlockElements(t) != 0;
}

// Dequantizes every row of one tensor; returns false on any row failure or
// non-finite value. Accumulates element/row counts.
bool DequantTensor(const gufo::core::GgufTensorInfo& tensor,
                   std::vector<float>* out_values,
                   std::uint64_t* rows_done) {
  const std::uint64_t elements = tensor.ElementCount();
  const std::uint64_t row_len = tensor.dimensions.empty() ? 0 : tensor.dimensions[0];
  if (row_len == 0 || elements % row_len != 0) return false;
  const std::uint64_t rows = elements / row_len;
  const std::size_t row_bytes =
      gufo::quant::EncodedSizeBytes(tensor.type, static_cast<std::size_t>(row_len));
  if (row_bytes == 0) return false;
  const auto* base = static_cast<const std::uint8_t*>(tensor.data);
  std::vector<float> row(static_cast<std::size_t>(row_len));
  if (out_values) out_values->reserve(static_cast<std::size_t>(elements));
  for (std::uint64_t r = 0; r < rows; ++r) {
    if (!gufo::quant::DequantizeRow(tensor.type, base + r * row_bytes, row.data(),
                                    static_cast<std::size_t>(row_len))) {
      return false;
    }
    for (const float v : row) {
      if (!std::isfinite(v)) return false;
    }
    if (out_values) out_values->insert(out_values->end(), row.begin(), row.end());
    ++*rows_done;
  }
  return true;
}

int RunStructural(const std::vector<std::string>& files) {
  for (const auto& path : files) {
    std::string error;
    auto reader = gufo::core::GgufReader::OpenFile(path, &error);
    if (!reader) {
      Fail("cannot open " + path + ": " + error);
      continue;
    }
    std::map<std::string, int> histogram;
    std::uint64_t quant_rows = 0, quant_elements = 0;
    for (const auto& tensor : reader->GetTensors()) {
      histogram[std::string(gufo::core::ToString(tensor.type))]++;
      if (!tensor.sized) {
        Fail(path + ": unsized tensor " + std::string(tensor.name));
        continue;
      }
      if (IsQuantized(tensor.type)) {
        std::uint64_t rows = 0;
        if (!DequantTensor(tensor, nullptr, &rows)) {
          Fail(path + ": dequant failed/non-finite on tensor " +
               std::string(tensor.name));
        }
        quant_rows += rows;
        quant_elements += tensor.ElementCount();
      }
    }
    std::cout << path << " tensors=" << reader->GetTensorCount() << " hist:";
    for (const auto& [type, count] : histogram) std::cout << ' ' << type << '=' << count;
    std::cout << " quant_rows=" << quant_rows << " quant_elements=" << quant_elements << '\n';
    // Genuine-tensor discipline for synth512 rungs: the rung type in the file
    // name must be present in the parsed histogram.
    if (path.find("synth512.") != std::string::npos) {
      const auto dot = path.rfind('.');
      const auto prev = path.rfind('.', dot - 1);
      const std::string rung = path.substr(prev + 1, dot - prev - 1);
      // llama.cpp's IQ2_S file_type recipe places IQ2_XS matrices with an
      // IQ3_S embedding (A-046 C-024 records the same mix), so that rung's
      // genuine-tensor proof is the IQ2_XS presence. Every other rung must
      // contain genuine tensors of its own type.
      const std::string expect = (rung == "IQ2_S") ? "IQ2_XS" : rung;
      if (!histogram.contains(expect)) {
        Fail(path + ": synth fixture lacks genuine " + expect + " tensors");
      }
    }
  }
  return g_failures == 0 ? 0 : 1;
}

int RunParity(const std::vector<std::string>& args) {
  if (args.size() % 2 != 0) {
    std::cerr << "--parity needs quant/ref pairs\n";
    return 2;
  }
  for (std::size_t i = 0; i < args.size(); i += 2) {
    const std::string& qpath = args[i];
    const std::string& rpath = args[i + 1];
    std::string qerror, rerror;
    auto qreader = gufo::core::GgufReader::OpenFile(qpath, &qerror);
    auto rreader = gufo::core::GgufReader::OpenFile(rpath, &rerror);
    if (!qreader || !rreader) {
      Fail("parity open failed: " + qpath + " / " + rpath + ": " + qerror + rerror);
      continue;
    }
    double max_abs = 0.0, sum_abs = 0.0;
    std::uint64_t compared = 0, exact = 0, over_tol = 0, tensors_compared = 0;
    for (const auto& tensor : qreader->GetTensors()) {
      if (!IsQuantized(tensor.type)) continue;
      const auto* ref = rreader->FindTensor(tensor.name);
      if (!ref) {
        Fail(qpath + ": ref lacks tensor " + std::string(tensor.name));
        continue;
      }
      std::vector<float> qvals, rvals;
      std::uint64_t qr = 0, rr = 0;
      if (!DequantTensor(tensor, &qvals, &qr) || !DequantTensor(*ref, &rvals, &rr) ||
          qvals.size() != rvals.size()) {
        Fail(qpath + ": parity dequant failed on " + std::string(tensor.name));
        continue;
      }
      ++tensors_compared;
      for (std::size_t j = 0; j < qvals.size(); ++j) {
        const double diff = std::abs(static_cast<double>(qvals[j]) - rvals[j]);
        max_abs = std::max(max_abs, diff);
        sum_abs += diff;
        ++compared;
        if (qvals[j] == rvals[j]) ++exact;
        const double tol = 1e-4 + 1e-5 * std::abs(static_cast<double>(rvals[j]));
        if (diff > tol) ++over_tol;
      }
    }
    std::cout << "PARITY " << qpath << " tensors=" << tensors_compared
              << " elements=" << compared << " exact=" << exact
              << " max_abs_diff=" << max_abs
              << " mean_abs_diff=" << (compared ? sum_abs / compared : 0.0)
              << " over_tol=" << over_tol << '\n';
    if (over_tol != 0) Fail(qpath + ": elements over tolerance vs ggml reference");
  }
  return g_failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  if (!args.empty() && args.front() == "--parity") {
    args.erase(args.begin());
    return RunParity(args);
  }
  if (args.empty()) {
    std::cerr << "usage: iq_fixture_gate_test [--parity] <gguf...> \n";
    return 2;
  }
  const int rc = RunStructural(args);
  if (rc == 0) std::cout << "IQ fixture structural gate: PASS\n";
  return rc;
}
