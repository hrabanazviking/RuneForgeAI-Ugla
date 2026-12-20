# W1 — Engine-Run Recon for MC9 Acceptance Sweep (32k / 128k / 262k / 500k)

Worker: W1, MC9 crew (Ugla Memory Campaign, M5 acceptance-sweep staging)
Date: 2026-12-18 (read-only recon on purpleraider; NO engine run, NO build, NO GPU work performed)
Scope note: Q4-060 is NOT a serve/HTTP soak. It is an engine-direct C++ ctest gate. A separate, older serve-path soak family (soak145/soak146, Gemma4 E4B, not Qwen4) is documented in §5 because it is the only proven `gufo serve llm` driver found on disk.

---

## 1. Q4-060 long-context soak — where it lives

| Item | Exact path (verified on disk) |
|---|---|
| Original draft | `~/src/gufo-f16-bench/qwen4/q4-060-draft/long_context_soak_test.cpp` (234 lines) |
| Adopted slice (worktree) | `~/src/gufo-q4-060/tests/families/qwen/qwen4exp/long_context_soak_test.cpp` — worktree `~/src/gufo-q4-060`, branch `yrsa/q4-060-long-context-soak`, HEAD `3a6dc45ba8d7fcdeef346e282c11b759af772223` (banked verdict commit, P7-C11) |
| CMake registration | `~/src/gufo-q4-060/tests/families/qwen/qwen4exp/CMakeLists.txt` lines 280-286: `add_executable(qwen4exp_long_context_soak_test long_context_soak_test.cpp)`, `add_test(NAME qwen4exp.long_context_soak COMMAND qwen4exp_long_context_soak_test)`, labels `qwen4exp;families;qwen;hip;gpu;gfx1151` |
| Built binary | `~/src/gufo-q4-060/build/gpu-test/tests/families/qwen/qwen4exp/qwen4exp_long_context_soak_test` (exists on disk) |
| Battery driver | `~/src/gufo-f16-bench/qwen4/p7c9-q4060/battery.sh` |
| Battery log / ctest log | `~/src/gufo-f16-bench/qwen4/p7c9-q4060/battery.log` and `~/src/gufo-f16-bench/qwen4/p7c9-q4060/LastTest.log` (copied by battery.sh from `build/gpu-test/Testing/Temporary/LastTest.log`) |
| Verdict record | `~/src/gufo-q4-060/docs/internal/models/qwen4-35b-a3b/Q4-060_RECORD.md` (committed in 3a6dc45b) |
| Staging spec | `~/src/gufo-f16-bench/qwen4/P7C7_PHASE7_STAGING_Q4060.md`; continuation: `P7C9_PHASE7_CONTINUATION_RECORD.md` |
| Main repo | `~/src/gufo-dev` is a DIFFERENT checkout (branch `yrsa/our-gufo`, HEAD `d16d8c06fd69a4a674eb19e1ea63b34022cc9be0`); it does NOT contain the soak test — the soak lives only in the q4-060 worktree / its draft dir. Do not look for it in gufo-dev. |

Q4-060 verdict (from Q4-060_RECORD.md, quoted): GATE FAILED at full 1M depth. Battery 33/35, CTEST_EXIT=8; failures were q4_artifact (by design) + long_context_soak. Prefill succeeded; decode/fidelity legs never ran (see §4).

---

## 2. How Q4-060 drove the engine — ENGINE-DIRECT, not serve

Source: `long_context_soak_test.cpp` (all quotes from that file).

- No HTTP, no server, no port. The test binary links the engine directly:
  CMake: `target_link_libraries(qwen4exp_long_context_soak_test PRIVATE gufo_qwen_qwen4exp_engine gufo_qwen4_35b_a3b qwen4exp_test_ops hip::host)`
  Includes: `"src/families/qwen/qwen4exp_engine/engine.hpp"`, `"src/families/qwen/qwen4exp_model/rope_scaling.hpp"`, `"src/models/qwen4_35b_a3b/traits.hpp"`, `"tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"`
- Model file is selected ONLY by environment variable (no CLI args):
  ```cpp
  const char* path = std::getenv("GUFO_QWEN4_GGUF");
  if (!path) { std::cout << "GUFO_QWEN4_GGUF unset: real-file legs skipped\n"; return 0; }
  ```
  Battery sets it to: `export GUFO_QWEN4_GGUF=/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf` (battery.sh). Also set by battery.sh: `GUFO_QWEN4_Q4KM_GGUF=/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q4_K_M.gguf`, `GUFO_QWEN4_CORRUPT_DIR=$HOME/src/gufo-f16-bench/qwen4/q4-013/corrupt` (both for other gates in the suite, not the soak).
- Load / context configuration (in-code, not flags):
  ```cpp
  constexpr std::uint32_t kNative = 262144;
  constexpr std::uint32_t k1M = 1048576;
  constexpr std::uint32_t kSync = 1048512;  // +512 generated < window
  const auto sc_1m = qwen4exp::RopeScalingForContext(k1M, kNative); // YaRN, factor asserted == 4.0
  qwen4exp::ModelOptions options;
  options.traits = &qwen4_35b_a3b::Traits();
  options.ops = &qwen4exp::rocm::testing::OpsForHidden(2048);
  options.max_context = k1M;
  options.rope_scaling = sc_1m;
  options.prompt_lookup = true;
  auto model = qwen4exp::Model::Load(path, options, &err);
  ```
  => Context depth is set by `ModelOptions.max_context` at load AND by the session window at `CreateSession`. To change depth for the MC9 sweep, a new/parameterised test must change BOTH constants — there is no runtime flag, env var, or argv for depth in this test.
- Session creation (speculative first, autoregressive fallback):
  ```cpp
  auto s = model->CreateSession(gufo::core::SessionMode::kSpeculative, ctx, &serr);
  if (s != nullptr) { *used = kSpeculative; return s; }
  s = model->CreateSession(gufo::core::SessionMode::kAutoregressive, ctx, &serr);
  ```
  Called as `fresh(k1M, &mode)` for the soak session.
- Prefill drive: a synthetic repeated-unit token stream, NOT a text file / prompt file:
  ```cpp
  const auto unit = model->Tokenize("The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. ");
  while (stream.size() < kSync) stream.insert(stream.end(), unit.begin(), unit.end());
  stream.resize(kSync);
  Require(session->Sync(stream, &err), "Sync full-depth stream"); // timed with steady_clock
  ```
  Print: `soak_prefill tokens=<kSync> sync_seconds=<s> prefill_tps=<kSync/s> mem_available_kb_at_depth1048512=<kb>`
- Decode drive: greedy, in-process, no sampler config:
  ```cpp
  GreedyStep(): argmax over s.Logits() (row size asserted 248320), then s.Evaluate(token, &err)
  Generate(s, count): loop GreedyStep+Evaluate
  // soak leg (b): 8 blocks x 64 tokens = 512 tokens, per-block timing + MemAvailable sample
  std::cout << "soak_decode block=<b> tokens_done=<n> depth=<kSync+n> decode_tps=<t> mem_available_kb=<kb>"
  ```
- Fidelity legs (c): (i) split-vs-whole — a second session Syncs first half (`prompt.subspan(0, kSync/2)`) then Syncs the full prompt (extension), generates 64 greedy tokens, asserts byte-identity with the whole-prefill first 64; print `soak_split_vs_whole=byte-identical tokens=64 depth=1048512`. (ii) structured probe — decoded 512-token continuation must contain >=10 occurrences of "capital"; prints `soak_continuation_capitals_count=` and `soak_continuation_first120=`.
- Memory measurement: `MemAvailableKb()` reads `/proc/meminfo` `MemAvailable:` directly in the test. Sample points: `mem_available_kb_before_load`, `mem_available_kb_after_load`, `mem_available_kb_after_create_1m`, `mem_available_kb_at_depth1048512`, then per decode block. Also ledger cross-checks: `model->ResidentBytes()`, `model->SessionBytes(mode, kNative)` pinned == 6363853864, `model->SessionBytes(mode, k1M)` pinned == 24634242088. Gate bounds: create delta < 4 GiB; at-depth delta (`mem_after_load - mem_at_depth`) < 24 GiB; prefill > 400 tok/s; decode > 5 tok/s/block; creep (`series.front()-series.back()`) < 4 GiB; headroom > 30 GiB at depth and at end.

---

## 3. How Q4-060 was actually launched (battery)

Exact driver: `~/src/gufo-f16-bench/qwen4/p7c9-q4060/battery.sh` (quoted):
```bash
#!/bin/bash
set -uo pipefail
dir=$(dirname "$(realpath "$0")")
cd "$HOME/src/gufo-q4-060"
exec >"$dir/battery.log" 2>&1
git rev-parse HEAD; grep MemAvailable /proc/meminfo
export GUFO_QWEN4_GGUF=/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf
# (+ Q4KM + CORRUPT_DIR exports, see §2)
~/.nix-profile/bin/nix --extra-experimental-features 'nix-command flakes' develop --command bash -c 'set -e; cmake --preset gpu-test; cmake --build build/gpu-test --target qwen4exp_ngram_test qwen4exp_{engine_session,...,feasibility_1m,long_context_soak}_test -j 8'
echo "BUILD_EXIT=$?"
grep MemAvailable /proc/meminfo
flock "$HOME/src/.gufo-sr-gpu.lock" ctest --test-dir build/gpu-test -R qwen4exp --output-on-failure
echo "CTEST_EXIT=$?"
cp build/gpu-test/Testing/Temporary/LastTest.log "$dir/LastTest.log"
```
Key points for MC9: build ONLY inside the nix dev shell (`nix develop`, preset `gpu-test`); GPU execution serialised by `flock ~/src/.gufo-sr-gpu.lock`; the battery runs the WHOLE qwen4exp suite (35 tests), not just the soak — a soak-only run would be `ctest --test-dir build/gpu-test -R qwen4exp.long_context_soak --output-on-failure` under the same flock, or the built binary directly with `GUFO_QWEN4_GGUF` set (no other args). Neither soak-only form was found used in any record — only the full battery form is proven.

Results landed in: battery.sh dir (`p7c9-q4060/battery.log`, `LastTest.log`); the soak's own numbers exist ONLY as stdout prints inside LastTest.log / battery.log (no JSON/TSV results file for Q4-060). Verbatim prints from the completed run (Q4-060_RECORD.md / battery.log):
```
mem_available_kb_before_load=121063700
mem_available_kb_after_load=81513456
ledger_resident_bytes=37279605248 load_delta_kb=3.95502e+07
mem_available_kb_after_create_1m=80507024
ledger_session_bytes native262144=6363853864 at1048576=24634242088
soak_prefill tokens=1048512 sync_seconds=555.14 prefill_tps=1888.73 mem_available_kb_at_depth1048512=54674920
accounting at_depth1048576_delta_kb=2.68385e+07
FAIL: resident step at full 1M depth is pass-width-sized (< 24 GiB), not depth-sized
```
The FAIL Require throws, so legs (b) decode time-series and (c) fidelity produced NO measurements in the completed run. History: first battery launch was killed mid-soak by the purpleraider reboot 2026-12-18 ~20:06 EST (`battery.log.p7c9-killed`, P7C9 record §2); relaunch 20:43 EST ran to completion 21:25:52 EST.

---

## 4. Mapping to the MC9 sweep depths (32k / 128k / 262k / 500k) — what exists and what does NOT

There is NO existing parameterised sweep and NO existing gate at exactly 128k, 262k-as-soak, or 500k. Each predecessor gate hard-codes its depth in a separate .cpp in `~/src/gufo-q4-060/tests/families/qwen/qwen4exp/`. Pattern is identical in all of them (ModelOptions.max_context + CreateSession window + repeated capitals unit + Sync + greedy Generate + /proc/meminfo MemAvailable):

| Sweep target | Closest existing gate (file) | Its exact constants | Gap |
|---|---|---|---|
| 32k (32768) | `yarn_32768_test.cpp` (Q4-055) | `kDepth=32704` (+64 gen = 32768), `kCtx=40960` (32768+8192 margin), `options.max_context=kCtx`, NO YaRN (`RopeScalingForContext(32768,262144)` asserted nullopt) | Exact-depth prefill+decode+split-vs-whole exists, but it is a YaRN-boundary gate, not a soak (no multi-block decode time series / creep check) |
| 128k (131072) | `depth_slope_test.cpp` (Q4-058) only | `kCtx=262144`, depths `kDepth1=131072`, `kDepth2=262144`, Sync to depth1 then Sync-extend to depth2, resident-slope measurement | No standalone 128k soak; 131072 appears only as the first slope point inside a 262144 window |
| 262k (262144 = native) | `depth_slope_test.cpp` (above) + ledger pins everywhere | `kNative=262144`; SessionBytes(native)=6363853864 pinned in soak/feasibility tests | No soak at native depth; depth_slope measures resident slope to the native edge, not sustained decode/creep |
| 500k (~524288 window) | `feasibility_1m_test.cpp` (Q4-059) only | `kMid=409600`, `kMidSync=409536` (+64 gen), `kMidCtx=524288` session window, load at `max_context=k1M=1048576` with YaRN sc_1m; prints `mid_prefill tokens=409536 ... prefill_tps=`, `mid_decode tokens=64 depth=409536 decode_seconds=` | Closest to 500k but depth is 409,600, window 524,288, load context 1M — NOT a 500k-depth soak; single 64-token decode, no time series |
| 1M (reference) | `long_context_soak_test.cpp` (Q4-060) | §2 above | Failed at at-depth sizing assertion; decode/fidelity legs unmeasured |

Implication for MC9 (recon finding, not a design): driving 32k/128k/262k/500k will require a NEW or parameterised soak test following the Q4-060 file's structure — per depth: set `options.max_context` (with `RopeScalingForContext(ctx, 262144)`; nullopt/no-YaRN at or below native 262144, YaRN factor >1 only above native), set the CreateSession window, set kSync = depth - decode_budget (Q4-060 used depth-64; feasibility used window/depth splits above), keep the MemAvailable sample points and per-block decode series. No existing file takes depth from argv/env — verified by reading all five files above.

Also relevant, in-process serving-runner path (not HTTP): `serving_runner_test.cpp` (Q4-047) drives `CreateQwen4expTextRunner` with `ext::TextRunnerOptions{ model_path=GUFO_QWEN4_GGUF, max_context=4096, session_count=1, speculative.backend=kLookup, max_draft_tokens=7 }` — proof the runner layer takes max_context the same way, but at 4096 only; no long-context runner run was found.

---

## 5. Serve path — how a `gufo serve llm` run is launched

### 5a. Proven serve-soak drivers (Gemma4 E4B, NOT Qwen4)
`~/src/gufo-f16-bench/soak145/run_soak145.sh` and `~/src/gufo-f16-bench/soak146/run_soak146.sh`. Binary: `BIN=~/src/gufo-f16-soak145/build-gpu/gufo` (soak145 builds it itself via nix develop + `cmake -S $W -B $W/build-gpu -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON -DENGINE_ENABLE_HIP=ON -DGUFO_BUILD_TOOLS=ON -DGUFO_EXTENSIONS=* -DGUFO_EXTENSION_DIRS=$W/extensions/gemma4`, target `gufo`; soak146 reuses that binary — NOTE: that build dir/binary was NOT present on disk at recon time). Model: `/home/volmarr/models/gufo/gemma4-e4b-heretic-housetuned.F16.gguf`.
Launch line (soak146, quoted from run_soak146.sh; soak145 identical except port 18745 and `--context 32768`):
```bash
GUFO_KV_CACHE_TYPE=f16 "$BIN" serve llm --host 127.0.0.1 --port 18746 --model "$MODEL" --served-model-name "$NAME" --context 65536 --cache-ram-bytes off > $B/serve_$1.log 2>&1 &
```
=> Context length on the serve path is the `--context N` CLI flag (per-session context tokens). soak145 used 32768, soak146 used 65536.
Driver pattern: flock `~/src/.gufo-sr-gpu.lock` held for the whole script; readiness polled by POSTing `{"model":<name>,"messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0}` to `http://127.0.0.1:<port>/v1/chat/completions` until HTTP 200 (240 x 2s in soak146); each leg is a fresh server start -> 1 deep leg -> kill -> wait for port free (GET /v1/models fails), plus one long-lived server driven through a sequence of legs. Drift sampled per leg: server VmRSS from `/proc/<pid>/status` + MemAvailable into `drift.tsv`.
Client: `soak_client146.py <port> <model> <tag> <kind> <promptfile> <gen>` (soak145: soak_client145.py) — per leg it POSTs BOTH `/v1/chat/completions` (natural, temperature 0, seed 1234) and `/v1/completions` (`ignore_eos:True, cache_prompt:False`), reads `usage.prompt_tokens/completion_tokens` and `timings.prompt_per_second / predicted_per_second` (= prefill/decode tok/s) from the completions response. Prompt depth is set by prompt FILE, not by a token-count parameter: `prompt49k.txt` / `prompt64k.txt` in soak146/ (server-reported prompt_tokens 49375 / 49362 in serve_fresh49a.log), `prompt24k.txt`/`prompt12k.txt`/`prompt_short.txt` from `~/src/gufo-sr8-soak/` in soak145.
Results landed in the soak dir: `results.jsonl` (one JSON per leg), `manifest.log`, `drift.tsv` (tag, rss_kb, memavail_kb), `driver.log`, `serve_<tag>.log` / `serve_long.log` (server log; per-request lines carry `prompt_tokens= prefill_tps= decode_tps= ttft_ms= rss_mib= host_available_mib=`), raw outputs in `raw/out_<tag>_nat.txt` and `raw/out_<tag>_batt.txt`, client errors in `client_err.log`.

### 5b. Serve flags in the current fork source
Source: `~/src/gufo-dev/src/cli/serve/serve.cpp` (also present in gufo-q4-060 tree).
- LLM options block: `-m, --model PATH` (required); `--mmproj PATH`; `--served-model-name ID` (repeatable); `-c, --context N` — "Context tokens per session (default: 0 = model native context)"; `--enable-yarn` — "Flash-Next: YaRN for --context above the native 262144; each session stays native until it holds more than 262144 tokens" (help text names Flash-Next; no Qwen4-specific serve/YaRN text was found in serve.cpp — grep for Qwen4 in that file returned nothing).
- Server options (`AddServerOptions`): `-i, --host IP` (default 127.0.0.1), `-p, --port N` (default 8080), `-j, --sessions N` (default 1, "Preallocated GPU request sessions"), `--max-connections N` (default 16), `--max-request-bytes N`, `--log-level`, `-v/--verbose`. Error if missing: "--model and a positive --context are required" / "--context must be at least 32" (llm path).
- No config FILE for serve was found in either soak driver or serve.cpp excerpts read — all configuration is CLI flags + env (`GUFO_KV_CACHE_TYPE=f16` in the soaks).

### 5c. NOT found (plainly)
- NO serve-path run of the Qwen4-35B-A3B Heretic model was found anywhere searched (`~/src/gufo-f16-bench/qwen4/**` battery/driver scripts, soak145/, soak146/): every Qwen4 long-context measurement on disk is engine-direct ctest. Whether `gufo serve llm --context <262144..1048576>` works for Qwen4, and whether it needs `--enable-yarn` above native, is UNVERIFIED by any record found.
- NO Q4-060 RECORD/results in JSON or TSV form; stdout-in-ctest-log only.
- NO soak-only (single-test) launch record for Q4-060; only the full-suite battery.sh form.
- NO prompt-file-based depth setting on the engine-direct path; depth there is the tokenised repeated-unit stream length in code.
- The soak145 build tree `~/src/gufo-f16-soak145/build-gpu/gufo` binary was not on disk at recon time (would need a rebuild to reuse that exact path).

---

## 6. One-line summary for the sweep planner
Engine-direct is the proven Qwen4 road: nix-shell build (preset gpu-test) -> flock ~/src/.gufo-sr-gpu.lock -> ctest/binary with GUFO_QWEN4_GGUF=/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf, depth hard-coded via ModelOptions.max_context + CreateSession window + Sync stream length, memory via /proc/meminfo MemAvailable, prefill via Sync timing, decode via greedy Evaluate loop. Serve is proven only for Gemma4 E4B at --context 32768/65536 on ports 18745/18746 with file-sized prompts and an HTTP client; Qwen4 serve at sweep depths is unproven on disk.
