# Testing

Which checks cover which change, and how to run them. Run the smallest check
that covers the change; correctness and model-owned quality limits must pass
before performance results count. CMake and CTest work with system
dependencies or inside `nix develop`.

## Commands

```sh
# Formatting on the editing host, using CI's pinned formatter
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
# Add --fix to apply formatting.

# Documentation changes
nix build .#checks.x86_64-linux.docs

# Hosted CPU/repository checks
nix flake check

# Focused test (replace the target and expression)
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --target minimax_h3_sampling_test
nix develop -c ctest --preset gpu-full -R '^minimax_h3_sampling_test$' --output-on-failure

# Host memory/undefined-behavior diagnostics
nix develop -c cmake --preset cpu-sanitizer
nix develop -c cmake --build --preset cpu-sanitizer
nix develop -c ctest --preset cpu-sanitizer --output-on-failure
```

Preset definitions, build options and repository mechanics are in
[development](development.md). Formatting and the Python
documentation/dependency checks run on the editing host without building Gufo;
their entrypoints are in `tools/ci/`.

Selection by preset: `gpu-fast` excludes `slow` and `external-model` tests,
`deepseek-gpu` and `qwen-gpu-kernel-oracle` select model/device suites, and
`gpu-full` covers the complete hardware tree. External-model tests require
their documented local artifacts. A skip due to an absent model or device is
not a quality pass.

## Rust components

Each Rust component is a crate in the Cargo workspace of the root
`Cargo.toml`, with a small C ABI. The `gufo-rust` crate in `src/core/rust`
links them into the one static library C++ links, so the standard library is
linked once. The workspace uses the toolchain pinned in `rust-toolchain.toml`.
`nix build .#checks.x86_64-linux.rust` checks rustfmt, clippy and all workspace
unit tests offline. `nix flake check` includes it; the CMake `check-pr` target does not lint Rust.
Outside Nix, run:

```sh
cargo fmt --all --check
cargo clippy --workspace --locked --offline --all-targets -- -D warnings
cargo test --workspace --locked --offline
```

CMake Debug builds use Cargo's development profile. RelWithDebInfo uses an
optimized profile with full debug information; with `BUILD_TESTING=ON` that
profile also enables debug assertions and overflow checks, matching the C++
test assertions, while shipped builds leave them off. Other configurations use
the release profile. CMake invokes Cargo on every build, leaving incremental
rebuild decisions to Cargo, and links the native system libraries that the
configured `rustc` reports for its standard library. The C++
sanitizer preset does not instrument the Rust library; it uses the development
profile when configured as Debug.

`png_test` checks expected RGB and RGBA bytes across color types, sample
depths, transparency, Adam7 interlacing, filters and EXIF orientations, and
encoder round trips. Its RGBA gamma, sBIT and chunk-precedence values were
recorded from libpng 1.6.59's simplified API (`png_image_begin_read_from_memory`
and `png_image_finish_read` with `PNG_FORMAT_RGBA`, from
`nix shell nixpkgs#libpng`); re-record them the same way after changing the
RGBA conversion.
It fixes the PNG port's intentional framing behavior: missing Adler trailers
and unknown non-letter chunks are accepted; bad IEND CRCs, nonempty IEND and
stray IDAT after text are rejected. APNG metadata is ignored while decoding
the default image. The test writes its own fixtures with stored deflate
blocks; no frozen decoder remains.

`jpeg_decode_test` decodes the JPEG fixtures in `tests/fixtures/jpeg`, which
libjpeg-turbo wrote once: gray, YCbCr from 4:4:4 to 4:1:0, RGB, CMYK and YCCK,
baseline, progressive, optimized, restart intervals and qualities 1 and 100,
at sizes that end inside an MCU. Each must decode to its recorded size and
pixel digest, and stay within 6 of libjpeg-turbo's pixels at three recorded
points; the border of an image with subsampled chroma may differ by 40. From
the fixtures the test derives metadata segments and EXIF orientations, which
must give the plain fixture's pixels, reoriented, and framing errors,
truncations and bit flips, each with its recorded outcome. Arithmetic coding, lossless JPEG, DNL markers,
scans that end early and an AC run past coefficient 63 are listed differences
from libjpeg-turbo, each with the outcome the Rust decoder must return.
`jpeg_decode_test --corpus DIR... [--repeat N]` decodes and times real photos.

`wav_decode_test` checks PCM16 values, the strict caller's status mapping,
truncation and limits, and propagation of C++ callback exceptions. Rust WAV
unit tests cover wider sample formats, float clamping, chunk layouts and limits.
Both C++ tests run in `check-pr`.

`audio_decode_test` tests `core::DecodeAudio`, `DownmixMono` and `Resample`
on generated audio: the float value of each WAV encoding (8- to 32-bit PCM,
32- and 64-bit float, A-law, mu-law) on both paths, every 16-bit, A-law and
mu-law value and `WAVE_FORMAT_EXTENSIBLE` on `kAll`, the strict path's float
clamping, the channel mean, also while decoding (`downmix_mono`), sines through the resampler from 8 to 192 kHz to 16 and 48 kHz
(passband error below 1e-4, stopband rms below 1e-5, soxr's output length),
small Ogg Opus, live WebM Opus and MP3 fixtures, and the status of each
rejection. It runs in
`check-pr`. The resampler and audio decoder crates also have Rust unit tests
covered by the workspace command above.
The decoder's tests compare its direct WAV sample conversion with symphonia's
PCM decoder bit for bit.
`embedding_gemma2_audio_decoder_test` compares EmbeddingGemma 2's decoder with
waveforms from the official librosa backend: 16 kHz probes within 2e-6;
resampled probes within 0.02 at the first sample, where soxr starts a
two-stage stream differently, and within 1e-3 and -55 dB of error energy
after it.

`base64_test` checks RFC 4648 vectors through the codec and audio callers,
round trips, canonical padding, decoded-size limits, data URLs and invalid
reference audio. Rust unit tests cover error ordering and the codec itself.

`http_request_test` checks expected head fields and framing through the C ABI,
both at once and one byte at a time. It fixes each intentional difference of
the port: strict request-line whitespace, token methods, valid UTF-8 targets,
no control bytes in targets or values, a 100-field limit, bare LF line ends
and one leading empty line. Rust tests also check query parameters, header
lists and caller errors. `http_server_test` checks parsing over a socket.

`multipart_test` checks `ParseMultipart` with each API's limits: the forms
captured from curl, Python requests, Node.js and Go in
`tests/fixtures/multipart` give their exact fields, also when the API stops
after one of the first three, and unique names reject the repeated `image[]`.
Every status and message the parser returns, each API's field limit and a
field consumer's exception are checked too, and a comment lists where 0.33.0
read forms differently. It runs in `check-pr`; the parser's Rust unit tests
check the RFC rules and the C ABI.

`websocket_frame_test` checks expected queued messages and reply frames through
the C ABI: fragments, pings, close codes, UTF-8, length encodings, truncation
and queue limits. Rust tests cover protocol rejections and buffer reuse;
`audio_websocket_test` covers sockets. All three parser caller tests run in
`check-pr`. The frozen C++ decoders and multipart parsers were retired after
their ports shipped in v0.34.0 or earlier. The audio decoder has no frozen C++ oracle; its independent
symphonia PCM and numerical resampler checks remain.

`gguf_header_test` checks the Rust GGUF header parser through its C++ caller,
`GgufReader::OpenMemory`, with expected results: every metadata value type as
the C++ variant holds it, strings that point into the parsed bytes, arrays of
every item type around the parser's block size, versions, alignments, sized
and unsized tensors, and the exact message of every rejection. Headers fill
each charge of the descriptor budget to its last byte and one byte past it;
the overrun names the limit, where 0.35.0 reported a malformed or over-long
entry. Truncations and byte changes must fail with a known message or open
tensors inside the buffer. GGUF files given as arguments must open and are
timed. It runs in `check-pr`; the crate's Rust tests cover the check order,
the budget and the C ABI.

`safetensors_header_test` compares the Rust safetensors header reader, through
`safetensors::Parse`, with frozen copies of the six 0.35.0 C++ parsers it
replaced in `tests/core/safetensors_reference.hpp`: LoRA, EmbeddingGemma 2,
Qwen3-ASR, Qwen3-TTS, Qwen-Image and MiniMax H3, whose own JSON number rules
are rebuilt on the core parser. Headers from a grid of types, shapes and
offsets, metadata, length fields, the layouts of three tensors and tensors
without elements among them, every truncation of four files and their
deterministic mutations must give each loader the tensors its old parser gave. A file the reader rejects that an old
parser accepted must break one of the stricter rules that loader takes on, which
the test confirms from the header itself; any other difference fails. Accepted
headers are checked against the rules independently. It runs in `check-pr`; the
crate's Rust tests cover each rule, the check order and the C ABI.

`json_parse_test` checks expected values, number tokens and member order, or
the message of each of the parser's 21 rejections, through `json::parse`:
whitespace and trailing input, NUL bytes, duplicate keys compared decoded,
number spellings, ranges and rounding (subnormals, results that round to zero
or overflow, halfway cases decided after 768 digits), escapes, surrogates and
ill-formed UTF-8, the depth limit of 128, a 1 MiB string with bad bytes
inserted and objects of 5,000 keys. Every allocation of the C++ builder is
failed once, for a value and for a rejection: its exception must reach the
caller. It runs in `check-pr`; the crate's Rust tests cover the integer fast
path, the string scan, the switch to a key set, long mantissas that offset
large exponents, failed allocations and the C ABI.

`json_schema_test` checks expected results of the Rust JSON Schema compiler
through its C++ callers: `JsonSchemaRegex` with ICU's sets, the string and
number lexemes, `IntersectMultipleOf` and `Format`. Patterns must accept, keep
alive or reject listed texts: ECMAScript classes and escapes, Unicode
properties, properties of strings such as `\p{RGI_Emoji_Flag_Sequence}`,
ill-formed UTF-8 read as U+FFFD, assertions, length bounds with their
`MaximumSuffix`, and `CanFinish` and `CanAdvance` far beyond the states.
Rejections and the size, nesting, repetition and state limits must give their
exception and message. String schemas check lengths in codepoints, escapes,
patterns, formats and canonical mask states; number schemas check bounds,
exclusivity, `multipleOf`, the plain-decimal spelling and `AcceptValue`. It
runs in `check-pr`; the crate's Rust tests cover the decimal arithmetic, the
keywords, a few languages and rejections, and the C ABI.

`chat_request_test` checks the Rust chat request decoder
(`src/core/chat_request`) through its C++ caller,
`src/cli/serve/chat_request.cpp`, and the three fragment shims
`openai_chat_test` calls. A fake environment serves fixed model names, fails
chosen image URLs, rejects chosen schemas and logs every call. Chat
Completions, Responses and Messages bodies with every field the decoder reads,
and one rejection per kind (parse errors, models, messages, images, tools,
tool choices, reasoning, limits, sampling, stop and format fields, and the
compatibility check), must give the expected request or rejection (status,
code and message) and log, under three server settings. A rejected fragment
leaves its request unchanged, where the 0.35.0 C++ decoders, retired after
the port shipped in v0.37.0, filled part of it. It runs in `check-pr`; the
crate's Rust tests cover the check order, the body view the C++ helpers get,
the C ABI and, under a failing allocator, `NO_MEMORY` instead of an abort for
copies of large values.

`cache_disk_manifest_test` checks the Rust disk manifest codec and CRC-64
(`src/core/cache_manifest`), through `src/cache/disk.hpp`, with expected
results. Manifests with row, window and private-state components encode to the
0.35.0 bytes under format version 2 or 3, pinned by length, header and
checksum trailer, and decode to the same fields with capacities that match the
metadata plan the store charges. Each limit is reached and exceeded: 2 Mi
tokens, 64 KiB of input, 256 components and 65,536 payload references.
Incoherent manifests and damaged, re-signed or relabelled bytes throw
`std::invalid_argument`; the plan rejects only broken structure, not a wrong
checksum, magic or version. Checksums match recorded CRC-64/ECMA-182 values
around both checksum paths and chain through their seed. It runs in
`check-pr`; the crate's Rust tests cover validation, every truncation and bit
flip, both checksum paths against a bitwise definition, the callbacks and the
C ABI. `cache_disk_test` checks the store around it.

The hosted Rust check uses Cargo's default test profile, with overflow checks
and debug assertions enabled. The Windows job builds the Rust library and C++
callers but does not run `cargo test`. A workspace registration check runs in
the Rust gate; it verifies every component manifest, linkage through the static
library, direct `extern crate` declarations and CMake header directories.

Hosted checks restore `/tmp/gufo-rust-cache` for sccache, separately from Cargo's
offline vendored sources and C++ ccache. Each Nix derivation runs its own server
against a private snapshot, then publishes complete immutable objects with atomic
renames. Shared entries are readable and writable by different Nix build users;
concurrent servers never write to the same local sccache directory. Keys include the pinned toolchain and
Nix inputs, prefer the same lockfile, and fall back to compatible older lockfiles.
Every run saves a fresh Actions cache key. Test executables still run on every
rebuilt check; an unchanged successful derivation reuses Nix's result cache.
[Validation and timings](rust-ci-validation/README.md) record the cold, warm
and deliberately broken-test checks.


## Hosted versus local checks

GitHub runs `nix flake check`: formatting, documentation, dependency inventory,
server-command checks and one CPU build/test derivation. The CPU suite runs the
`check-pr` selection from [cmake/Checks.cmake](../../cmake/Checks.cmake) with up
to four CTest slots, and validates a separate lock-mode CLI build. It does not build ROCm, download weights, run H3 qualification or run
whole-tree clang-tidy. Missing-model skips remain visible and are not quality
passes. The workflow cancels superseded runs and has a 25-minute limit.

```sh
# Focused CMake contract subset for local iteration (also used on Windows)
cmake --preset cpu-test
cmake --build --preset pr --parallel 4

# Individual CPU check, or explicit qualification tools
nix build .#checks.x86_64-linux.tests
nix build .#static-analysis
nix build .#h3-manifest
nix build .#h3-quality
nix build .#h3-ml-quality
```

Static analysis and the three H3 qualification packages above are explicit-only: `nix flake check`
excludes them and the six CTest suites labelled `h3-qualification`. Their tests
remain available through those packages or an explicit local CTest selection.

The default Nix CPU suite also excludes `serving_bench_test`. Run its mocked
benchmark-client/reporting regressions explicitly when changing those tools:

```sh
nix develop .#checks.x86_64-linux.tests -c python3 tests/tools/serving_bench_test.py
```

The default `.clang-tidy` runs the static analyzer and selected correctness
checks. Run it explicitly against an affected source file:

```sh
nix develop -c clang-tidy -p build/cpu-test src/core/sampling.cpp
```

The compilation database must already be configured (the `cpu-test` preset
exports it).

Full CPU builds need Python NumPy for the offline tool tests. GPU model oracles
need the documented local weights; use focused targets and CTest labels before
running the complete tree. H3 development normally needs an analytic primitive,
one transformer block or one denoiser forward. Full video generation and LPIPS
are release/quality qualification, not routine PR work. `nix flake check` is the canonical hosted CI command.

For Qwen image-prefix changes, build `qwen_vision_serving_test` with `gpu-test`
and run it with `MODEL DRAFT_OR_DASH IMAGE_DIRECTORY --append-only`.
The directory needs `red.png` and `blue.png`. This compares complete target
logits when images are attached early or after a cached prefix, including
snapshot restoration and sampled Flash-Next MTP replay.
Qwen27B also checks exact restoration after cancellation between layers.
Use the [HTTP continuation check](server.md#hip-execution)
for cancellation, thinking controls and disk restart.

## NPU device checks

The dev shell carries the IRON toolchain (`.#iron`: mlir-aie and Peano) and
sets `GUFO_IRON_PYTHON`. CMake then compiles the in-tree NPU designs
(`src/core/npu/kernels`, `cmake/GufoNpuDesigns.cmake`) and adds
`npu_device_test`, which runs `npu::Q8Gemm` against a double reference. It
exits as skipped without an NPU. `gufo diagnose --section npu` reports the
accel node, driver, firmware and whether XRT opens the device.

```sh
nix develop -c cmake --preset cpu-test
nix develop -c cmake --build --preset cpu-test --target npu_device_test
nix develop -c ctest --preset cpu-test -R '^npu_device_test$' --output-on-failure
```

## Boundary and link-graph gates

Three repository gates describe who may reach the serving tier; all three are
`cpu;repository` CTest tests and run in the hosted selection.

```sh
# No src/cli include from a model, family, cache, src/ext or public API source
python3 tools/ci/check-extension-isolation.py --fail-on-serving-boundary
# The same scan with every location listed
python3 tools/ci/check-extension-isolation.py --fail-on-serving-boundary --details
# No link edge from below gufo_ext_runtime to gufo_serving or gufo_http
python3 tools/ci/check-target-graph.py --report build/<dir>/gufo-link-graph.json
```

`gufo-link-graph.json` is written by the configure step
(`cmake/TargetGraph.cmake`) and holds the transitive link closure of every
model and support library declared in a `library.json`, plus `gufo_core`,
`gufo_cache`, `gufo_cache_hip` and `gufo_ext_runtime`. Only explicitly allow-listed HIP libraries may be listed under `absent`,
and only when the report records `hip: false`; missing protected names fail.
Unsupported interface expressions fail configuration. The checker itself has unit coverage in `tests/tools/`.

`ext_runtime_neutral_contracts_test` builds inside the isolated extension
fixture project and links only `gufo_ext_runtime` among Gufo libraries (plus
OpenSSL for public crypto-header coverage): the neutral continuation
bases, host memory budgets, reasoning tags and device-probe default have to
work with no serving or HTTP target even defined. The capture and backing-plan
contract is cache-owned and is covered by `cache_adapter_test`.

For Windows extension-header and runtime changes, the **Check Windows extension
contracts** job runs this fixture independently of the package build. It uses
the hosted ClangCL toolset and only OpenSSL from the application's vcpkg baseline;
it does not require the HIP SDK or media dependencies. Rerun that individual job
while iterating. The full package job still validates the production toolchain.
On a Windows development host with OpenSSL installed, the same focused check is:

```powershell
cmake -S tests/extensions/fixture -B build/windows-extensions -A x64 -T ClangCL -DOPENSSL_ROOT_DIR=C:/path/to/openssl
cmake --build build/windows-extensions --config RelWithDebInfo --parallel 4 --target extension_runtime_test extension_role_test ext_runtime_neutral_contracts_test
ctest --test-dir build/windows-extensions -C RelWithDebInfo --output-on-failure --no-tests=error --timeout 60 -R '^(extension_runtime_test|extension_role_test|ext_runtime_neutral_contracts_test)$'
```

Qualify performance with a `BUILD_TESTING=OFF` artifact: test-preset binaries
keep assertions on inside the serving sources, unlike production.

## Text API functional tests

Use [tests/functional/](../../tests/functional/README.md) for live API regression
checks. Its single runner starts a private server and covers SDK transports,
sampling defaults/overrides, tools, thinking, images, concurrent isolation,
cancellation and RAM/disk replay. Select focused suites and the affected
AR/speculative model modes; full model runs stay outside hosted CI.

## Match validation to the change

| Change | Relevant checks |
| --- | --- |
| Documentation | `check-docs.py`: links, anchors, JSON examples, public-page and figure rules ([docs/AGENTS.md](../AGENTS.md)) |
| Loader/container/tokenizer | independent fixtures, malformed/truncated input, exact token IDs |
| Kernel or quantizer | analytic oracle, affected layer/model boundaries, declared quality limits |
| Attention or state layout | long-context boundaries, snapshot/restore, fresh-versus-reused state |
| Sampling/speculation | distributions, proposal/rejection/residual draws, seeded replay, EOS commit |
| Scheduler/server | direct-versus-HTTP behavior, independent batched requests, multi-turn reuse, cancellation, failure and shutdown |
| Performance | affected quality gates followed by one comparable release measurement |

Broaden testing when a change crosses shared ownership boundaries or a failure
reveals an unresolved risk. Full model sweeps, media generation, and repeated
timing runs are not the default development loop.

Model-owned procedures and outstanding qualification gaps live with the model:

- [DeepSeek V4 Flash](models/deepseek-v4-flash/QUALITY.md)
- [Qwen3.8 27B](models/qwen3.8-27b/QUALITY.md)
- [Qwen3.8 Flash-Next](models/qwen3.8-flash-next/QUALITY.md)
- [MiniMax H3](models/minimax-h3/QUALITY.md)
- [Qwen3-TTS](models/qwen3-tts/QUALITY.md)
- [Qwen3-ASR](models/qwen3-asr/QUALITY.md)
- [EmbeddingGemma 2](models/embeddinggemma-2/QUALITY.md)
- [Qwen-Image-2.1](models/qwen-image-2.1/QUALITY.md)

## Independent references and artifacts

Prefer hand-checkable analytic fixtures or the source checkpoint in a pinned
official runtime. A promoted Gufo build is a regression reference; agreement
with it alone does not establish upstream correctness. Record checkpoint
storage type separately from compute and accumulation precision.

Unchanged-arithmetic refactors retain exact boundaries. Reassociated kernels
need declared numerical limits and model-level checks. Quantization is
evaluated against a full-quality teacher with distribution, perplexity, and
capability gates. Do not loosen tolerances or silently replace goldens to
admit a change.

Golden artifacts record immutable model and oracle revisions, file hashes,
tokenizer/template identity, prompt/token-stream hashes, dtypes, parameters,
and schema version. Large tensor/logit dumps stay outside Git. Keep small
independent fixtures and concise results needed to reproduce qualification;
see [benchmark artifact retention](benchmarks.md).

## Matched-token and layer comparisons

Tokenize once and feed the same predetermined history to teacher and
candidate. Compare full next-token distributions at each position before
appending the next evaluation token. Free-running text diverges after one
different choice and cannot isolate numerical or quantization error.

Relevant metrics include non-finite counts, normalized-logit error, KL,
teacher-token NLL/perplexity, top-1 agreement, and top-k overlap. See
[benchmark quality methodology](benchmarks.md#quality-method-matched-token-per-position).
For a discrepancy, capture the earliest changed embedding, normalization,
attention/recurrent state, routed expert, layer output, or LM-head boundary.
Preserve the failing input and add a focused reproducer before fixing it.

Pin sampling controls, seeds, cache history, and batching when testing replay.
Run longer multi-turn cases when session reuse or EOS handling changes.
Do not average away numerical mismatches or classify device failures as passes.

## Performance evidence

Compare identical model artifacts, prompt/output counts, context depths,
batching, sampling, and cache state. Measure request latency and aggregate
throughput separately. Run baseline and candidate close together; add
repetitions only when noise or a suspected regression requires them.
Record hardware/software identities and the exact timed scope. Use
[profiling tools](performance.md) to explain a gain before retaining it.

## Sub-2-bit coherence grading (IQ1_S class)

Adopted from Project Aesir's S-095 design (transfer roadmap T3;
full method, evidence, and the four-case proof gate in
[the T3 record](models/qwen3.8-27b/T3_IQ1S_COHERENCE_GRADING.md)).

Token-exact parity is impossible by construction for IQ1_S: ggml's
own CPU and CUDA IQ1_S kernels disagree with each other (Aesir
S-029, court D-01 — forced ids 25 vs 4142 at sys3 step 1, with
Q4_K_M/IQ2_M controls 16/16 exact in both backends). Acceptance for
sub-2-bit rungs (IQ1_S, IQ1_M) is therefore coherence grading:
expectations derived from the reference implementation's own
behaviour on the same files, with the kernel disagreement recorded
as the standing caveat in the rung's QUALITY.md entry.

A sub-2-bit rung is graded on:

- **Census first.** Parse the artifact's tensor-type histogram;
  filenames lie. Grade only files proven to carry genuine
  target-type tensors.
- **Dequant parity.** The CPU `DequantizeRow` oracle must be
  bit-exact against ggml's dequantization of the same artifact
  (max_abs_diff = 0), and any new decoder bit-exact against the
  CPU oracle. Divergent values are a defect; divergent *tokens*
  are not, for these rungs.
- **Raw prompts, recorded oracle.** Grade generation against
  llama.cpp CPU on raw prompts (`llama-completion -no-cnv`;
  chat-template rendering by any comparator is a comparator
  artifact). Record the oracle backend per row; CPU vs CPU only.
- **Behaviour class, not an ideal.** Greedy generations on a fixed
  factual/prose/structured battery are scored with a pre-registered
  text scorer (garbage → non-alpha → echo → too short → repetition
  / low diversity → gibberish → off-topic) and must fall in the
  same class as the reference's own generations on the same file
  and prompt. Where the reference itself degrades (it does, at
  1 bit), that degradation is the expectation.
- **Evidence vs band.** Teacher-forcing rank/gap is filed as
  evidence where a forward surface exists; the ≥95% rank≤2
  matched-token band does not apply to sub-2-bit rungs.
- **Verdict classes.** COHERENCE-FAITHFUL; NOT PROVEN BY
  CONSTRUCTION (the standing D-01 caveat, not a rung failure);
  comparator-stability re-check (carried open with re-open
  criteria, the D-03 pattern). No unexplained rows.

## Divergence court

Every divergence a campaign records gets a written verdict from a
named class list, or is carried open with named re-open criteria —
no unexplained rows. The classes: **near-tie** (rank ≤2, sub-logit
gap — the faithful band), **comparator artifact** (template
rendering, BOS rendering, backend mismatch, prompt-boundary step-0),
**file degeneracy** (the reference itself is degenerate, or the
filename lies about the census), **site contention** (timings under
contention are not baselines), **engine defect** (fixed in the sweep
that found it), and **carried open** (with the measurement, artifact
and outcome that would settle it). Standing rules: never grade
against a template-rendered comparator (raw-oracle rule, oracle
backend recorded per row); census before grading; audit
shape-specialized kernels for silent no-op fallbacks; record
verdicts as measured — a revision supersedes by addition, never by
erasure. Full text, provenance (Aesir's S-048 court, D-01 to D-16)
and this fork's worked examples: [divergence court](divergence-court.md).

## Allowed ctest failures (battery hardening, 2026-11-30)

A full cpu-test ctest run on this tree is green **except** the
failures listed below. Each entry is proven pre-existing: it
reproduces on a tree that does not contain the change under test,
so it cannot be that change's regression. The base pair was proven
at base 092494b6 (T1 gate battery, 237/239) and re-confirmed on
every integrated battery since (230/232 at f8d873f0). The four
extension-gate failures were proven by the Llama F5 leg
(`docs/internal/models/smollm2/F5_RECORD.md`, commit 90af6be9):
they reproduce on the pristine F4 tree 288a597d, which predates
the F5 change entirely. Post-fix F5 standing was 241/247 with only
these pre-existing/expected failures.

| Test | Why it fails | Pre-existing evidence |
| --- | --- | --- |
| `http_server_test` | **Retired 2026-11-30 (sr9).** Was: subprocess abort, assertion at `tests/cli/http_server_test_support.hpp:435`, exit 134. Root cause was a serve defect, not the harness: `drain_body` in `src/core/http_server/src/connection.rs` waited a full 10 s stall for the first body frame of an already-rejected request, past the harness's 3 s socket timeout (recv EAGAIN), and polling the body of an `Expect: 100-continue` rejection made hyper send the interim 100 before the final status. Both fixed in connection.rs (500 ms first-frame grace; no drain when the client awaits 100-continue). | Identical abort re-run at base 092494b6 (coordinator); carried as a known base failure in every campaign battery since. After the sr9 fix: 3/3 direct runs pass and a full cpu-test ctest run at f3ad1591 + sr9 passes it in-suite (238 tests, only the other five rows of this table failing). |
| `qwen_chat_template_test` | Fails identically with the change under test stashed — independent of the probe change it was first measured beside. | Re-run at base 092494b6 with the probe change stashed (Worker A); same standing at f8d873f0. |
| `check_extension_isolation_test` | The llama family library names (hip_common / kernels / text) collide with another family's manifests — an F4-era manifest naming matter. | Verified failing on the pristine F4 tree 288a597d (gpu profile), per F5_RECORD.md @ 90af6be9. |
| `extension_target_ownership_gate` | Same F4-era manifest naming collision as `check_extension_isolation_test`. | Verified failing on the pristine F4 tree 288a597d (gpu profile), per F5_RECORD.md @ 90af6be9. |
| `extension_link_graph_gate` | On the HIP-off (cpu-test) profile there is no kernels target: "protected target gufo_llama_kernels cannot be absent in this configuration". Passes on the gpu profile. | Verified failing on the pristine 288a597d cpu-test profile, per F5_RECORD.md @ 90af6be9. |
| `check_target_graph_test` | Same HIP-off profile cause as `extension_link_graph_gate`: the protected kernels target is absent when HIP is off. Passes on the gpu profile. | Verified failing on the pristine 288a597d cpu-test profile, per F5_RECORD.md @ 90af6be9. |

### Further pre-existing failures proven at pristine 14216f7f, full-suite runs 2026-11-30

The two full-suite branch runs of the speed + robustness campaign
(sr1 at 7151cfe8 and sr2 at 476cbab5, both branched off base
14216f7f) proved further failures that predate this campaign's
changes. sr2 additionally built a pristine 14216f7f worktree and
re-ran the suspects against it. These entries are a separate
group from the six above: they were proven at 14216f7f, not at
the older bases cited there, and three of them are not failures
at all but tests that could not run.

| Test | Why it fails | Pre-existing evidence |
| --- | --- | --- |
| `kernel_resources_test` | Fails identically at pristine base. It flags scratch usage on other families' kernels — a property of the base tree, not of any change under test. | Identical failure against sr2's pristine 14216f7f worktree; sr1's run agrees. |
| `persistent_deltanet_test` | Aborts identically from pristine base binaries. The test memcpys into `arena.d_kv_cache`, which is null under the FP16-KV policy. | Identical abort from pristine base binaries in both the sr1 and sr2 runs. |
| `qwen_ssm_ops_test` | Fails identically at pristine base: it reports "state buffer without rows" after its exact-match checks pass. | Identical failure at pristine base (sr1 and sr2 runs agree); detail from sr2. |
| `qwen_image_21_weight_upload_test` | **Not run:** the target fails to build at base 14216f7f (stale test target; the error chain is disjoint from the campaign diffs). | Build failure reproduced at base 14216f7f in the sr1/sr2 full-suite runs. |
| `inference_backend_gpu_test` | **Not run:** the target (the qwen27b serving test) fails to build at base 14216f7f, as above. | Build failure reproduced at base 14216f7f in the sr1/sr2 full-suite runs. |
| `qwen38_flash_next.in_pass_checkpoints`, `qwen38_flash_next.layered_prefill`, `qwen38_flash_next.stage_seam` | **Not run:** the external model fixtures these tests need are absent from the machine (they are labelled `external-model` and skip without their model variables). | Absent fixtures on the campaign machine during the sr1/sr2 full-suite runs at base 14216f7f. |

### Load-sensitive tests — not allowed failures

Four tests — `strix_prompt_smoke`, `serve_cli_test`,
`prompt_cli_test`, and `bench_cli_test` — failed under
full-suite parallel load in sr2's run and **passed on individual
rerun**. They are **not** allowed failures and do not belong in
either list above. The rule for them:

- A failure of one of these four counts as a regression **only
  if it also fails on a solo rerun**.
- A load-only failure (fails in the full suite, passes solo)
  must be recorded in the run's notes, with the solo-rerun pass
  cited; it does not block banking.

Standing rules:

- **Any ctest failure outside this list is a regression and
  blocks banking** until it is fixed or proven pre-existing by
  the same standard (reproduction on a pristine tree that
  predates the change) and added here with its evidence.
- **Removing an entry requires fixing the test** and citing the
  green run (commit + battery) in the commit that removes it.
  An entry is never removed merely because it is old or
  inconvenient.

## The F16-era battery (Ugla, renewed 2026-12-10, F16-159)

The F16 speed + robustness campaign (slices F16-001…158) grew the
battery on both sides of the tree. This section is the campaign's
renewal of this page: the new citizens, how the gemma4 suite runs,
and the exact allowed-failure set the evidence supports at the
campaign head `1942466e` (F16-157). The core allowed-failure tables
above are unchanged by the campaign; the gemma4 allowed set is
filed in its own table below and is governed by the same standing
rules (a failure outside the filed set is a regression; removing
an entry requires fixing the test and citing the green run).

### The gemma4 suite

The extension suite runs from a GPU build tree with the model
environment exported; without it the model tests **skip**, and a
skip is not a pass (the three allowed failures below all skip
silently without the environment, so battery evidence gathered
without it is void):

```sh
export GUFO_GEMMA4_MODEL=/home/volmarr/models/gufo/gemma4-e4b-heretic-housetuned.F16.gguf
export GUFO_GEMMA4_MTP_MODEL=/home/volmarr/models/gufo-speed/mtp-gemma-4-E4B-it.Q8_0.gguf
export GUFO_GPU_FLOCK_HELD=1   # when the caller already holds the GPU flock
nix develop -c cmake --preset gpu-test   # configure (build-gpu tree)
# then, in build-gpu: ctest -L gemma4 -j 1
```

Suite size: **62 tests** at `1942466e`, standing **59/62 passed**
(F16-157 battery, 2026-12-10) with failures only in the allowed
set below. The suite stood at 11 tests when the campaign opened
(F16-017 battery) and grew slice by slice; every addition below
was banked green on its own slice battery except where the
allowed table says otherwise.

New gemma4 citizens by phase (test file → slice):

- Phase 1 (PLE, F16-017…034, banked on the extension line before
  the fold into `extensions/gemma4/`): `gemma4.config` (PLE
  admission checks), `gemma4.layer_scalar`, `gemma4.ple_gather`,
  `gemma4.ple_gather_ops`, `gemma4.ple_proj`, `gemma4.ple_proj_ops`,
  `gemma4.ple_inject`, `gemma4.ple_inject_ops`,
  `gemma4.ple_prefill_ops`, `gemma4.ple_rung_load`,
  `gemma4.ple_audit`, `gemma4.ple_boundaries`,
  `gemma4.ple_continuation`.
- Phases 3–5 (decode/prefill): `gemma4.prefill_decode_consistency` (F16-079),
  `gemma4.attention_regression` (F16-082),
  `gemma4.chunked_prefill_boundary` (F16-080),
  `gemma4.chunked_prefill_scheduling` (F16-095),
  `gemma4.prefill_attention_512` (F16-090).
- Phase 6 (speculation): `gemma4.mtp_precision` (F16-102),
  `gemma4.graph_spec` (F16-109), `gemma4.rollback_audit`
  (F16-110), `gemma4.acceptance_telemetry` (F16-111),
  `gemma4.spec_regression` (F16-112).
- Phase 7 (memory): `gemma4.logprobs_device` (F16-116),
  `gemma4.gtt_budget` (F16-117), `gemma4.arena_sizing` (F16-120).
- Phase 8 (numerics): `gemma4.norm_variance_ops` (F16-132),
  `gemma4.determinism` (F16-138), `gemma4.kv_q8_recheck`
  (F16-139, allowed-failure citizen — see below),
  `gemma4.oracle_hygiene` (F16-140), `gemma4.numerics_battery`
  (F16-142).
- Phase 9 (robustness): `gemma4.type_validation` (F16-149-D1),
  `gemma4.telemetry_serve_surface` (F16-157),
  `gemma4.robustness_regression_logic` +
  `gemma4.robustness_regression` (F16-160, nightly-class -- see
  the robustness subsection below). The rest of Phase 9
  (F16-145…158) banked as bench harnesses and records, not ctest
  citizens; F16-160 folds their gates into the battery.

New core citizens by slice (under `tests/`): the attention
telemetry pair (F16-081: `tests/core/attention_telemetry_test.cpp`,
`tests/models/llama/attention_telemetry_test.cpp`), the Phase 4
llama/qwen attention set (F16-067/068/070/073/080/082/092:
wide-head, small-head-dim, context, regression, consistency and
chunked-prefill-boundary tests under `tests/models/llama/` and
`tests/models/qwen/hip/attention/`), the Phase 5 prefill set
(`prefill_attention_gqa`, `prefill_attention_small`,
`prefill_long`, `dequant_cache`), and the Phase 8 numerics pair
(`tests/core/softmax_range_test.cpp` F16-134,
`tests/core/sampling_numerics_test.cpp` F16-137). The full GPU
build tree at `1942466e` enumerates **457 tests** (`ctest -N`).

### Allowed gemma4 failures — exactly three

Each entry is proven pre-existing by the sr2 standard: it
reproduces on a tree or build that does not contain the change
beside which it was measured, or — for `gemma4.kv_q8_recheck` —
the test is new but the defect it files is in code that predates
the campaign, proven by the slice that wrote the test. All three
failure signatures were re-confirmed live at `1942466e` on
2026-12-10 (F16-159 spot run, model environment exported,
`~/src/gufo-f16-bench/doc159/spot3.log` on purpleraider).

| Test | Why it fails | Pre-existing evidence |
| --- | --- | --- |
| `gemma4.artifact` | Driver-environment artifact: fails in 0.07 s with `FAIL: 31B dimensions` when the model environment is exported; skips without it. Identical in every campaign battery since F16-112. | F16-112 battery (identical failure); F16-116 record (driver-env classification); F16-138/139/157 batteries unchanged; F16-159 spot run reproduces the exact line. |
| `gemma4.target` | `FAIL: greedy MTP differs from AR` on the primes prompt — the F16-101-1 MTP-vs-AR greedy divergence class (near-tie numerics: decode mean KL 1.3e-7, top-1 22/22 on the verification rows; MTP is not byte-identical to AR on this class). | Proven on base in F16-116: the base build at d8a65be0/e13c6704 produces the identical failure with identical numerics and counters (`~/src/gufo-f16-bench/logits116/base_target.log`). Carried by the F16-113 verdict. |
| `gemma4.kv_q8_recheck` | The F16-139-D1 engine defect: the q8_0 KV single-token **decode** attention path (`DequantQ8Lane`/`DequantQ8PackedLane`) produces all-NaN logits for the first 4 positions and wrong logits thereafter; the prefill WMMA read of the same cache grades clean. The test files this verdict permanently; q8_0 KV stays opt-in, F16 KV the default. | F16-139 filed the test and the diagnosis together: the broken path is pre-campaign code, the healthy prefill path is the control. The test's acceptance is the D1 repair's gate — it goes green, unmodified, only when the decode path is fixed. | **CORRECTION (C7 audit, 2026-12-18): HEALED by F16-187 (`e3ff20ac`, ancestor of fork main); post-heal battery 63/65 with only `gemma4.artifact` + `gemma4.target` failing. This allowed-failure entry is STALE — `gemma4.kv_q8_recheck` must NOT be counted as an allowed failure without re-verification.**

### Load-sensitive gemma4 tests — not allowed failures

The rule of the core list applies unchanged: a failure counts as
a regression only if it also fails on a solo rerun under the
flock on an idle machine.

- `gemma4.prefill_regression` — band-edge marginal: failed the
  F16-157 neighbours run at 0.9686× of baseline (band ≥ 0.97)
  and **passed solo** minutes later (132.04 s, ctest exit 0);
  it had also passed inside that night's gemma4 battery. The
  F16-116 contention verdicts (harness `CONTENTION_SUSPECT`,
  rc=2) are the same class.
- `gemma4.logprobs_device` — failed once in the F16-144
  full-suite run and **passed solo** on the same tree (12.40 s).
- `gemma4.decode_regression` — its one campaign timeout
  (F16-082 battery) was a nested-flock deadlock in the battery
  runner (missing `GUFO_GPU_FLOCK_HELD=1` export); the guarded
  re-run passed (219.91 s). A timeout with that harness cause is
  a runner artifact, not a test verdict.

### Core battery standing at the campaign head

The core allowed set above is unchanged: the F16 campaign added
no core allowed failure. The one core name that recurs in
campaign batteries, `persistent_deltanet_test`, already stands
in the pristine-14216f7f table; it remains the sole failure of
the `speculative` label (11/12, F16-139/140 batteries). The two
documented unbuildable targets (`qwen_image_21_weight_upload_test`,
`inference_backend_gpu_test`) remain unbuildable on the gpu-test
preset at `1942466e` (F16-144 battery), as filed in that table.

### check-docs standing at this renewal

`tools/ci/check-docs.py` (and the Nix `docs` check built on it)
reports **10 errors at `1942466e`, none in this page and none
introduced by the F16 campaign**: eight broken local links inside
the vendored `research/mimiralloc/` snapshot tree, and two public
pages not linked from `docs/README.md` or `docs/models/README.md`
(`docs/BIFROST_SECOND_BRAIN_INFERENCE_OFFLOAD_2026-11-19.md`,
`docs/speed-campaign-baseline-gemma4-26b.md`). The failure set is
byte-identical before and after this renewal (F16-159 ran the
checker on both trees and diffed the output). Those ten are a
pre-existing documentation debt carried openly, not part of the
battery's allowed-failure set above; fixing them is editorial
work on other pages, outside this slice.

### The robustness battery and the nightly class (F16-160)

Phase 9's verdicts were earned by serve-level drills, most of
them far too long for the per-change battery: the soaks at
32768/65536 (F16-145/146), the 24 h endurance run (F16-147), the
leak hunt (F16-148), the 2 h thermal run (F16-153), the 2 h
8-client abuse soak (F16-154) and chaos day (F16-158). F16-160
folds the phase into the standing battery in two tiers:

- **Nightly-class ctest citizens** (labels
  `slow;nightly;robustness`, excluded from `gpu-fast` like every
  `slow`/`external-model` test; run with `ctest -L nightly`):
  `gemma4.robustness_regression` drives battery-scale versions
  of the injection + drill legs against a side serve of the E4B
  F16 rung -- the six corrupt-artifact cases of F16-149 (the
  wrong-type case is the F16-149-D1 replica and must now be
  rejected like the other five), the F16-150 runtime insults
  with a health proof after every group, the F16-151 graph
  fallback boundary (graph-on output byte-identical to eager),
  the F16-152 speculation faults (truncated drafter refused;
  corrupt drafter refused or AR-identical), and three kill -9
  restart drills in the F16-155 shape -- and grades them with
  `tools/robustness_regression.py`. Its host-only twin
  `gemma4.robustness_regression_logic` runs in every battery and
  proves the gates bite on synthetic degraded results. Battery
  scale is stated in the checker: minutes of GPU time, reduced
  counts; the full-scale numbers are the Phase 9 records.
- **Nightly-class bench harnesses** (on purpleraider under
  `~/src/gufo-f16-bench/`, run at full scale on the nightly
  cadence, records in the campaign folder): `soak145`,
  `soak146`, `endurance147`, `leak148`, `thermal153`,
  `abuse154`, `chaos158`, plus the full-scale originals of the
  folded legs (`inject149`, `insult150`, `graph151`, `spec152`,
  `restart155`). A full-scale failure files a defect slice; it
  does not silently widen the allowed set.

One Phase 9 finding is carried as a named defect, not an allowed
failure: **F16-158-D1** -- under a >16-way request flood the
excess is dropped at the connection layer instead of receiving
the serve's clean HTTP refusal. The robustness checker records
its occurrence as a note (the serve stays healthy and every
admitted request answers correctly); the defect stands until its
own fix slice closes it. The allowed gemma4 failure set above
is unchanged by F16-160: exactly the same three entries.
