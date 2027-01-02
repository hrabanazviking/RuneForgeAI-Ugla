# Sága's cumulative repository improvement ideas

**Author: Sága | RuneForgeAI Research Skald**

Historical daily review proposals for this repository only. These are research and maintenance suggestions, not approved implementation tasks, completed changes, or test results. Source pins are recorded where the originating report provided them; early editions may not include a pin. Later work may supersede proposals. Zero-idea entries mark the absence of a qualifying new proposal, not an assertion that no improvements exist.

## 2026-12-16

Source pin not recorded in the originating report.

1. `GUFO_PLATFORM_ONLY`: explicit presets for host-only/HIP; compare targets.
2. `GUFO_RELEASE_VERSION/GUFO_REVISION`: include provenance in binaries; compare commits.
3. Root `include_directories`: use target-owned include paths; build isolated targets.
4. C/C++ standard flags: compile target slices across declared compiler matrix.
5. Required packages: emit feature-package diagnostics; simulate a missing package.
6. `_GUFO_XRT_PREFIXES`: validated explicit override; test incomplete installations.
7. Build type: keep single-/multi-config preset semantics; test both generators.
8. `CompilerCache.cmake` integration: report CPU/HIP eligibility; compare cold/warm profiles.
9. `CMAKE_INSTALL_RPATH_USE_LINK_PATH`: audit relocated installation dependencies; stage smoke fixture.
10. `BUILD_TESTING`/`GUFO_BUILD_TOOLS`: emit evidence-tagged platform/target matrix; compare actual generated targets.

## 2026-12-17

Source pin not recorded in the originating report.

1. TestHash: store golden expected values independently of the production helper to avoid mirrored regressions.
2. TestRemainders: group by modulus and annotate failures with the modulus and seed; verify diagnostics with one deliberately mismatched fixture expectation.
3. TestBf16Bits: separate positive zero and negative zero bit checks; compare raw expected signs.
4. TestTable: parameterize read order across rows, so order dependence is observable.
5. TestQuantizedRows: compare inputs with constant and alternating signs to separate bias and scaling checks.
6. TestQ8Rows: assert exact integer reconstruction independently of float tolerance for synthetic integer fixtures.
7. TestDistantRows: report relevant offset and requested row when comparing distant reads to speed diagnosis.
8. TestReplacedPath: assert cleanup of both fixture paths after normal completion; use temporary-directory lifecycle checks.
9. TestCounters: test a second read with the same fixture and document whether counters are cumulative.
10. Q4-033_RECORD.md: include named expected rows, weight identifier, and verification tool version so the real-table check can be repeated.

## 2026-12-18

Source pin not recorded in the originating report.

1. At GUFO_QWEN4_GGUF dispatch represent missing-model skip in test metadata, not a successful zero-check message; verify dashboard classification.
2. In runner setup print a structured backend and model identity record to disambiguate comparisons; check report schema against a stub.
3. At kBaseline annotate tokenizer/model assumptions and validate fixture IDs against a fingerprint before comparison.
4. At Seconds report explicit time units in each record so benchmark parsers cannot confuse milliseconds and seconds.
5. At benchmark error handling include which test leg failed rather than only a global failure; force a stub initialization error.
6. At TextRunnerOptions centralize common options before deriving experimental variants to avoid accidental difference in test legs; compare option snapshots.
7. Add a separate small deterministic test for the no-model dispatch path; verify no attempt to allocate a model.
8. In NullGuard label that branch as test-only in result metadata, preventing misread as production measurements; check rendered report.
9. In the benchmark gather prefill and decode durations into separate fields; verify an injected clock's phase accounting.
10. At the qwen4exp test executable add machine-readable verdict output without removing current concise console summaries; compare outcome labels.

## 2026-12-19

Default branch `main` at [`a6d1d65bd693`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/a6d1d65bd69339488e5a3e41c00b9b07dd72347c); active.

1. In src/cli/memory_env.hpp:ParseFraction, distinguish syntactically valid finite fractions from nonfinite or range-error conversions with a field-specific startup diagnostic; check accepted decimals, overflow and nonfinite values in a parser fixture.
2. In ApplyMemoryEnv, parse overrides into a temporary configuration and commit only if all variables are valid, allowing tooling to reuse it without seeing half-applied settings; check a valid first field followed by an invalid later field.
3. In ApplyMemoryEnv, document and test the difference between an unset variable, an explicitly empty override, and a value deferred for GTT resolution, so startup tooling explains why the final cap was selected.
4. At text_generation_scheduler.cpp add per-request queue-wait and service-time fields to make latency bottlenecks separable; validate using a stepped clock.
5. At text_generation_scheduler.cpp compare one short and one long synthetic request for bounded scheduling delay; track the tail independently of throughput.
6. At text_generation_scheduler.cpp distinguish cancellation before admission from cancellation after admission in counters; check mock scheduling events.
7. At text_model_runner.cpp normalize absent versus explicit false tool strictness as distinct parsed states where the API contract calls for it; test tool definitions without running a model.
8. At text_model_runner.cpp snapshot the validation error when a documented field type is wrong; assert the diagnostic names the field.
9. At text_model_runner.cpp build a fake-runner parity fixture for ordinary streamed and buffered response metadata; compare the common fields only.

## 2026-12-20

Default branch `main` at [`a6d1d65bd693`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/a6d1d65bd69339488e5a3e41c00b9b07dd72347c); active.

1. src/cli/memory_env.hpp ParseU64: parse into a temporary before publishing the output even when trailing characters invalidate an otherwise numeric prefix; check an invalid suffix leaves a sentinel output untouched.
2. src/cli/memory_env.hpp ApplyMemoryEnv: inject the environment lookup function to isolate tests from process-global variables; exercise two override sets in separate test objects.
3. src/cli/memory_env.hpp trim_overage parsing: make a dedicated nonzero-denominator rational parser shared by flag and environment ingestion, retaining exact integer semantics; compare equivalent forms and zero denominator diagnostics.
4. src/cli/memory_env.hpp ParseU32: express the upper bound with the type's numeric_limits and table-test maximum, maximum plus one, and negative spelling to pin the intended conversion contract.
5. src/cli/memory_env.hpp ParseFraction: adopt a locale-stable decimal conversion for lifecycle reproducibility, independently of range validation; compare dotted decimals under C and a comma-decimal locale.

## 2026-12-21

Default branch `main` at [`a6d1d65bd693`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/a6d1d65bd69339488e5a3e41c00b9b07dd72347c); active.

1. src/mem/memory_governor_config.hpp MemoryGovernorConfig: emit a machine-readable, unit-annotated effective setting summary for diagnostic tools, independent of live sampling; compare byte, millisecond and dimensionless fields in a fixture.
2. src/mem/memory_governor_config.hpp threshold arithmetic: add a three-value rounding fixture just below, at, and above a hundred-byte boundary, protecting integer exactness when settings code is refactored.
3. src/mem/memory_governor_config.hpp KvUnsupportedAction: maintain an exhaustive serialization round-trip for every supported enum value so new settings do not silently render as the default; build a closed two-value fixture.
4. src/mem/memory_governor_config.hpp baseline and floor settings: document the ownership and unit of each baseline and floor field in generated operator reference text; build a schema test that makes an unannotated added field visible.

## 2026-12-22

Default branch `main` at [`a6d1d65bd693`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/a6d1d65bd69339488e5a3e41c00b9b07dd72347c); active.

1. src/cli/serve/text_generation_scheduler.cpp OutputBudget.TryReserve: create a deterministic test of concurrent ordinary reservations using a fake barrier and small byte limits, asserting the maximum observed count stays within the configured limit without relying on timing.
2. src/cli/serve/text_generation_scheduler.cpp OutputBudget.Release: adopt a debug invariant that released bytes cannot exceed the owned reservation, surfacing accounting mistakes at the test boundary rather than silently wrapping a counter; exercise a balanced synthetic reservation lifecycle.
3. src/cli/serve/text_generation_scheduler.cpp SessionTable: introduce a small read-only record type for slot snapshots so callers do not retain request lifetime just to display progress; compare compact slot snapshots before and after an ordinary mock completion.
4. src/cli/serve/text_generation_scheduler.cpp ScheduledRequest: consolidate the publication wait fields into a typed episode state with an explicit completed or exhausted reason; unit-test state transitions with a fake clock without real disk reads.
5. src/cli/serve/text_generation_scheduler.cpp ScheduledRequest: similarly model prefix wait as an episode carrying leader identity and elapsed duration; a mock completed leader and expired deadline should lead to distinct diagnostics.
6. src/cli/serve/text_generation_scheduler.cpp ScheduledRequest.pending_progress: separate pending progress update timestamps from generated-token samples so display throttling does not bias measured token timing; test a synthetic progress-only interval.
7. src/mem/memory_governor_config.hpp ValidateMemoryGovernorConfig: document the exact finite numeric domain for thrash_rate_per_s and use an explicit finite check alongside positivity; test ordinary positive, zero and nonfinite values using only configuration fixtures.

## 2026-12-23

Default branch `main` at [`a6d1d65bd693`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/a6d1d65bd69339488e5a3e41c00b9b07dd72347c); active.

1. src/mem/ledger.cpp ParseMeminfo: verify the KiB field's unit rather than silently applying a multiplier to an arbitrary suffix; unit-test recognized and malformed text records.
2. src/mem/ledger.cpp ParseBuddyinfoPageBlocks: require at least one valid parsed order count before marking a zone usable; an empty zone record should be distinguishable from an explicit zero-count zone. Test a shortened synthetic record.
3. src/mem/ledger.cpp ParsePsiLine: reject conflicting duplicate documented keys while allowing unknown future keys, preventing later values from silently replacing earlier measurements. Test repeat-equal, repeat-conflicting and unknown fields.
4. src/mem/ledger.cpp ParsePsiTotalUs: add max-value and one-over fixtures generated independently of the parser, preserving exact integer interpretation at representational boundaries.
5. src/mem/ledger.cpp ParsePressure: verify the first-occurrence policy for a malformed record followed by a valid record against the stated rule; pin the intended behavior in a two-line text fixture with no real system reads.
6. src/mem/promise_cap_guard.hpp PromiseCapGuard.Release: preserve a distinct terminal state for an already-released guard versus one that never installed—useful for consistent lifecycle reporting. Test status after normal and repeated release using a test ledger.

## 2026-12-24

Default branch `main` at [`a6d1d65bd693`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/a6d1d65bd69339488e5a3e41c00b9b07dd72347c); active.

1. src/mem/ledger.hpp RoundUpToPage: provide checked page-rounding arithmetic for representational limits rather than wrapping before division, keeping invalid sizes distinct from zero; test zero, exact multiple, one-over and maximum size_t.
2. src/mem/ledger.hpp StateLedger Add/Sub: instrument checked debug accounting for unexpected over-release without encouraging silent saturation in release builds; compare synthetic balanced and mismatched sequences before selecting the production policy.
3. src/mem/ledger.hpp StateLedger.TryCharge: explicitly check size_t addition overflow even in uncapped mode, so unlimited policy does not mean capacity arithmetic can wrap; test a local ledger near the numeric boundary.
4. src/mem/pressure_contract.hpp PsiSnapshot: add independent per-line availability or a typed partial-sample status so absent some/full fields cannot be confused with measured zero; test a synthetic single-line valid sample.
5. src/mem/pressure_contract.hpp PressureRung: define an explicit display-name contract independent of enum ordinal values, allowing telemetry parsers to retain forward compatibility; round-trip the four current labels and handle an unknown future label.
6. src/mem/pressure_contract.hpp kPressureContractVersion: maintain a golden field-semantics manifest checked when public snapshot meaning changes rather than relying solely on a comment; compare synthetic previous/current schema descriptions and require deliberate version evolution.

## 2026-12-25

Default branch `main` at [`a6d1d65bd693`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/a6d1d65bd69339488e5a3e41c00b9b07dd72347c); active.

1. src/mem/ledger.cpp ParsePressure: clarify whether duplicate line selection means first valid occurrence or first physical occurrence, since parsing state is set only after success; lock intended behavior with malformed-first/valid-second and valid-first/malformed-second fixtures.
2. src/mem/ledger.cpp DerivePsiRate: clear derived rate state before early returns or require fresh output explicitly, ensuring reutilized snapshots cannot retain obsolete validity from a prior derivation; test matching and subsequently mismatched samples.
3. src/mem/ledger.cpp ReadPressure: include acquisition duration in a separate sample diagnostic, helping consumers recognize delayed reads instead of treating every timestamp as equivalent; use fake start/finish monotonic timestamps.
4. src/mem/ledger.cpp HeapCoversHost: express the comparison through guarded subtraction rather than potentially overflowing summed capacities; test tiny host size, exact floor boundary and representational extremes without allocating memory.
5. src/mem/ledger.cpp PressurePath: represent unsupported resource values explicitly instead of silently reading the memory path for an unrecognized enum; test enum decoding and named valid resources using a file-provider stub.
6. src/mem/promise_cap_guard.hpp StateBudgetFromEnv: add an explicit opt-in strict configuration mode distinguishing empty and absent environment values, keeping deployment misconfiguration visible when a value was explicitly set; use isolated simulated environment cases.

## 2026-12-26

Default branch `main` at [`a6d1d65bd693`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/a6d1d65bd69339488e5a3e41c00b9b07dd72347c); active.

1. extensions/gemma4/cycle_trace.cpp Distributions: check each sparse row has equal ID and value counts before serialization, preserving replay alignment; build two small valid and malformed synthetic distribution rows.
2. extensions/gemma4/cycle_trace.cpp Floats: adopt a deliberate representation for nonfinite measurements so the resulting line remains strict JSON and missing observations are distinguishable; compare finite, unavailable and nonfinite mock values.
3. extensions/gemma4/cycle_trace.hpp CycleRecord: add a schema revision so offline analysis can distinguish old and new trace shapes rather than infer them from missing fields; test two versioned synthetic records.
4. extensions/gemma4/cycle_trace.cpp FormatCycleRecord: check monotonic stage timestamps and report invalid timing separately from legitimate zero-duration stages; construct records with equal, ordered and reversed timestamps.
5. extensions/gemma4/cycle_trace.cpp CycleTrace::Write: surface post-write and flush failure via a diagnostic status or explicit error contract instead of silent loss; test a failing mock stream without stressing filesystem or GPU.
6. extensions/gemma4/cycle_trace.hpp CycleRecord: add an opaque cycle-local seat identifier distinct from the shared forward number so simultaneous trace rows remain distinguishable offline; fixture two independent sessions in one batch.
7. extensions/gemma4/cycle_trace.cpp FormatCycleRecord: define an optional field-presence contract for calibrated measurements rather than treating policy-inapplicable zero prices as measured zero; compare two synthetic records using different policy modes.

## 2026-12-27

Default branch `main` at [`2b434f93d10c`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/2b434f93d10c8f4aa1c5fc3db2cc713daedf1148); active.

1. extensions/gemma4/draft_vocab.cpp CommonSymbol: use a validated scalar UTF-8 decoder before classifying one-symbol pieces, preserving consistent ranking of malformed byte tokens; test valid Latin, punctuation and boundary scalar fixtures alongside invalid byte sequences.
2. extensions/gemma4/draft_vocab.cpp DraftHeadOrder: explicitly check that rank-vector size matches tokenizer vocabulary cardinality before constructing the ordering, preventing ambiguous partial results; use a tiny stub tokenizer with matched and inconsistent metadata.
3. extensions/gemma4/draft_vocab.cpp DraftHeadOrder: document and verify the stable tie policy between equal creation ranks and common-symbol ranks, allowing reproducible vocabulary order across implementations; use synthetic ties with known token indices.
4. extensions/gemma4/chat_template.cpp PyFloat: check the conversion error result before interpreting scientific output, giving template callers typed diagnostics instead of parsing an incomplete buffer; inject a conversion failure in a CPU-only helper test.
5. extensions/gemma4/chat_template.cpp PyStrRepr: differential-test representation of Unicode nonprintable scalar values as well as ASCII controls against Python formatting, improving cross-runtime template fidelity; use ordinary synthetic strings.
6. extensions/gemma4/chat_template.cpp Iterate: replace heuristic byte grouping with a decoder whose invalid-input behavior matches the template contract, preserving valid character boundaries; compare mixed ASCII, combining characters and invalid UTF-8 examples.
7. extensions/gemma4/chat_template.cpp DictSort: avoid duplicating the vector of member pointers when applying stable sort, retaining equal-key insertion order while lowering temporary allocations; measure allocation count on a synthetic metadata object.
8. extensions/gemma4/chat_template.cpp PyTrim: explicitly cover the documented Python whitespace repertoire in a table-driven differential fixture, avoiding regression when decoder behavior changes; compare known whitespace-only and mixed-character test inputs.

## 2026-12-28

Default branch `main` at [`67fdaf65ded9`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/67fdaf65ded93937d5bf24e37cae4a3ffc308f1f); active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: Offline tooling only: model format and benchmark artifact modules; today's memory and speed campaign excluded..

1. tools/gufo/safetensors.py read_header: validate declared header size against the known file length and a configurable metadata budget before allocating the read; synthetic 8-byte oversized header, truncated valid-size header and valid tiny tensor.
2. tools/gufo/safetensors.py validate_file: reject bool values where JSON shape dimensions and data offsets must be integers; fixture true/false versus integer 0/1 with identical payload lengths.
3. tools/gufo/safetensors.py read_tensor: validate offset within tensor extent and exact requested read length, distinguishing a truncated file from a completed lazy read; test negative offset, past-end, short payload and ordinary read.
4. tools/gufo/model_bench/artifacts.py merge_rows: disallow retention of prior rows when source/model/table/fingerprint provenance differs, or give each row explicit provenance rather than relabeling under new metadata; compare tiny synthetic artifacts with matching and different fingerprints.
5. tools/gufo/model_bench/artifacts.py load_artifact: validate artifactType, schemaVersion and rows container before merging; preserve a clear incompatible-artifact diagnostic, with synthetic wrong version, scalar rows and valid artifact.

Limitations: Proposal only; no tests executed or code changes. No padding; historical overlap checks applied.

## 2026-12-29

Default branch `main` at [`6451d1af15d8`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/6451d1af15d875af71d476a7a99aa9cbdf522353); active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: tools/gufo/safetensors.py and tools/gufo/model_bench/artifacts.py; offline only.

1. tools/gufo/safetensors.py validate_file: make zero-element tensor policy explicit instead of rejecting every equal-offset range without distinguishing empty tensors from malformed nonempty payloads; compare zero-dimensional, zero-extent and ordinary tiny tensor fixtures against the supported format contract.
2. tools/gufo/safetensors.py sha256_file: validate chunk as a positive bounded integer so a zero-size read cannot report an empty-file digest for a nonempty source; test a tiny file with zero, valid and excessive read size.
3. tools/gufo/safetensors.py inspect_snapshot: clarify and enforce whether shard paths must be flat names or support nested directories, because the discovered shard set currently uses root glob names; test synthetic nested and flat layouts.
4. tools/gufo/safetensors.py load_json_bytes: distinguish nonstandard JSON NaN/Infinity constants from a syntactically valid header by rejecting them during parse even in optional metadata; tiny metadata fixtures with finite and nonfinite values.
5. tools/gufo/model_bench/artifacts.py new_artifact: copy source, fingerprint and notes into a snapshot rather than keeping mutable caller references, so delayed writes don't relabel measurement provenance; mutate synthetic nested inputs after creation and compare saved record.
6. tools/gufo/model_bench/artifacts.py public_command: provide platform-independent basename treatment for Windows-style paths in addition to slash-delimited ones, leaving ordinary flags untouched; fixture Linux, Windows and harmless nonpath arguments.
7. tools/gufo/model_bench/artifacts.py save_artifact: distinguish successful atomic content publication from a later chmod failure in the result so retries won't mistakenly discard already recorded measurements; mock chmod refusal after writing a temp fixture.

Limitations: Static proposal-only; no execution or changes. Limited to inspected source and compared cumulative ledger; no padding.


## 2026-12-30

Default branch `main` at [`3dbde23a4e12`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/3dbde23a4e12758b0b78ff120cb3510cefc5271e); public, active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: Static source sampling at verified default commit: tools/gufo/model_bench/artifacts.py, tools/gufo/model_bench/config.py, tools/ci/check-docs.py, tools/bench/coherence_scorer.py. Cumulative SAGA_IDEAS.md read and compared, including prior dated sections. No execution or exhaustive audit.

1. **tools/gufo/model_bench/config.py BenchConfig.tables** — Detect table ID collisions when variant suffixes overlap explicit table names
   - Payoff: Prevent unrelated benchmark rows sharing artifact files
   - Check: Two synthetic table definitions with same generated ID
2. **tools/gufo/model_bench/config.py BenchConfig.require_files** — Collect all missing role arguments in one preflight diagnostic
   - Payoff: Avoid repeatedly launching preflight for one missing input
   - Check: Two required roles absent
3. **tools/gufo/model_bench/config.py parse_file_args** — Reject unknown variant names and duplicate conflicting role/variant inputs
   - Payoff: Catch mistaken command-line configuration
   - Check: Two paths for one role and unknown variant
4. **tools/gufo/model_bench/config.py load_config** — Validate expected model, reference, tables and variants structures before runtime code uses them
   - Payoff: Give targeted configuration errors
   - Check: Malformed nested schema fixture
5. **tools/ci/check-docs.py check_public_pages** — Keep original source line offsets through prose filtering
   - Payoff: Accurate diagnostic line numbers after fenced blocks
   - Check: Filler after fenced example at known source line
6. **tools/ci/check-docs.py check_figures** — Parse SVG attributes using a constrained XML parser rather than only double-quote regular expressions
   - Payoff: Recognize equivalent valid figure markup and enforce same policy
   - Check: Single quotes and multiline attribute fixture
7. **tools/bench/coherence_scorer.py clean** — Strip only identified leading/trailing harness framing not generated lines with the same prefix
   - Payoff: Do not discard legitimate prose
   - Check: Synthetic story containing Generated mid-text
8. **tools/bench/coherence_scorer.py lexical** — Make dictionary availability explicit in returned scoring metadata and skip or flag unavailable lexical gate
   - Payoff: Avoid false failures on machines without system wordlist
   - Check: Absent dictionary fixture versus populated one
9. **tools/bench/coherence_scorer.py score** — Report very short or empty output separately from measured four-gram ratio
   - Payoff: Distinguish insufficient measurement from real repetition
   - Check: 0 through 5 tokens
10. **tools/bench/coherence_scorer.py score** — Record raw threshold decision before display rounding and include rule identifier
   - Payoff: Reproducible benchmark grading near thresholds
   - Check: Synthetic exact boundary and just-over cases



## 2026-12-31

Default branch `main` at [`4964787e02c5`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/4964787e02c50b127bfa0c0be2c1dfc3dc0b05a9); public, active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: bounded pinned-source sample and cumulative idea-ledger comparison. No execution.

1. **tools/gufo/model_bench/config.py BenchConfig.substitute** — Offer a dry-run placeholder manifest listing the roles resolved for each table and their variant source (specific or wildcard).
   - Payoff: Makes bench configuration auditable before loading models.
   - Check: Use fixture role arguments and assert reported resolution matches the command list.
2. **tools/gufo/model_bench/config.py TableSpec.workload_tables** — Require stable ordering of workload-table IDs across equivalent config objects with varying insertion order, or document ordering as intentional.
   - Payoff: Keeps benchmark reports reproducible.
   - Check: Compare two synthetic config maps in opposite insertion orders under explicitly chosen policy.
3. **tools/gufo/model_bench/config.py parse_file_args** — Distinguish a directory from a readable model file in the offline preflight.
   - Payoff: Produces targeted diagnostic prior to expensive startup.
   - Check: Pass a temporary directory and zero-byte fixture under known role; test file-type validation independently.
4. **tools/gufo/model_bench/config.py BenchConfig.reference_speculative** — Validate reference argument array as strings before copying.
   - Payoff: Avoids treating a malformed string as individual command characters.
   - Check: Test string, integer list, valid string list, and missing optional config.
5. **tools/bench/coherence_scorer.py score** — Report an explicit insufficient-4gram-evidence state for fewer than four generated words.
   - Payoff: Avoids interpreting short valid replies as degenerate from zero denominator.
   - Check: Compare empty, one-word, three-word, and four-word fixture outputs.
6. **tools/bench/coherence_scorer.py loop_coverage** — Report complete repeated-span length separately from matched suffix proportion, clarifying the period prefix not counted by current metric.
   - Payoff: Improves interpretation of repetition reports without changing historic metric.
   - Check: Compare periodic synthetic streams of known repeated-span and suffix lengths.
7. **tools/bench/coherence_scorer.py lexical** — Record dictionary source identity in result metadata without including its content.
   - Payoff: Distinguishes scorer drift due to dictionary data rather than inference changes.
   - Check: Use two inert lexicons with same text input and compare provenance field.

Coverage note: 7 qualifying public proposals; bounded sample, no code changes or tests executed.


## 2027-01-01

Default branch `main` at [`d6e3aaa10a23`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/d6e3aaa10a2315819918b44134af20f76bff3bc9); public, active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: bounded pinned-source sample and cumulative idea-ledger comparison. No execution.

1. **tools/gufo/model_bench/config.py BenchConfig.tables** — Detect unknown workload fields: Validate common and workload-level configuration keys with explicit extension policy.
   - Payoff: Avoid typos silently changing comparison workload.
   - Check: Synthetic misspelled key and extension field..
2. **tools/gufo/model_bench/config.py BenchConfig.table** — List available identifiers on lookup failure: Include a bounded valid-ID list in offline diagnostics.
   - Payoff: Simpler benchmark setup.
   - Check: Unknown identifier among three configured tables..
3. **tools/gufo/model_bench/config.py BenchConfig.substitute** — Validate unresolved role token syntax: Distinguish malformed placeholder token from ordinary literal flags during offline configuration validation.
   - Payoff: Prevent confusing benchmark setup failures.
   - Check: Fake valid role, incomplete braces, literal argument..
4. **tools/gufo/model_bench/artifacts.py merge_rows** — Add per-row measurement date: Retain dates on each row across multiple incremental updates instead of one document-wide note.
   - Payoff: Identify precise ages of stale rows.
   - Check: Three offline incremental artifacts on different dates..
5. **tools/gufo/model_bench/artifacts.py new_artifact** — Inject date for deterministic offline test: Accept a clock/date parameter defaulting to UTC today.
   - Payoff: Reproducible artifact snapshots.
   - Check: Fixed midnight UTC and two successive synthetic artifacts..
6. **tools/ci/check-docs.py main** — Machine-readable diagnostic summary: Optionally serialize individual checks and counts to JSON while retaining exit status and existing words.
   - Payoff: Easier docs CI automation.
   - Check: Synthetic broken relative link, parse result and compare exit..
7. **tools/ci/check-docs.py check_figures** — Detect duplicate local identifiers: Validate identifier uniqueness inside each SVG independently of prefix matching.
   - Payoff: Avoid ambiguous local reference resolution.
   - Check: Toy SVG two identical prefixed IDs and a unique control..
8. **tools/bench/coherence_scorer.py first_repeated_4gram** — Distinguish overlap repeats: Report whether earliest repeated ngram overlaps its predecessor or occurs in disjoint ranges.
   - Payoff: More useful diagnostic for repetition behavior.
   - Check: Toy repeated words with overlap and separated repetition..
9. **tools/bench/coherence_scorer.py score** — Tag metric implementation revision: Include explicit scorer schema/calibration version alongside metrics.
   - Payoff: Avoid mixing historical results after threshold/algorithm changes.
   - Check: Two synthetic result versions with same metrics..
10. **tools/bench/coherence_scorer.py garbage** — Separate invalid-text observation from lexical counts: Document nonprint character count separately from token anomaly count in receipt.
   - Payoff: Explains malformed output without conflating denominators.
   - Check: Toy Unicode replacement and escaped-control cases..

Coverage note: 10 qualifying public proposals; bounded sample, no code changes or tests executed.


## 2027-01-02

Default branch `main` at [`99e481617c14`](https://github.com/hrabanazviking/RuneForgeAI-Ugla/tree/99e481617c14dcae98d4383295bf118d34641056); public, active.

Proposal-only review by Sága | RuneForgeAI Research Skald. Scope: bounded pinned-source sample and cumulative idea-ledger comparison. No execution.

1. **tools/gufo/model_bench/artifacts.py merge_rows** — Compatibility gate for retained evidence: Compare prior and fresh fingerprints, table and mode before retaining older rows; mark mismatched rows incomparable
   - Payoff: Avoid implying mixed runtime measurements form one coherent benchmark
   - Check: Two synthetic mismatched fingerprints and equal control
2. **tools/gufo/model_bench/artifacts.py load_artifact** — Artifact version validation: Validate artifactType and schemaVersion and classify unsupported version separately from missing file
   - Payoff: Better offline analysis
   - Check: Mock legacy unsupported and valid artifact
3. **tools/gufo/model_bench/artifacts.py new_artifact** — Measured source digest: Record explicit input model content fingerprint when available, separate from model display ID
   - Payoff: Comparable benchmark receipts
   - Check: Invented same label and two different digests
4. **tools/gufo/model_bench/config.py TableSpec.speculative** — Strict option type: Require explicit boolean instead of truthiness for workload speculative setting
   - Payoff: Prevent misleading experimental labels
   - Check: String false and valid false fixtures
5. **tools/gufo/model_bench/config.py BenchConfig.file** — Resolved source reason: Distinguish explicit variant file versus wildcard-resolved file in non-sensitive receipt
   - Payoff: Clarifies configuration provenance
   - Check: Two fictional roles and default override
6. **tools/bench/coherence_scorer.py ngrams** — Window-boundary fixtures: Test exact n, n−1 and n+1 words for correct window count
   - Payoff: Reliable scoring denominator
   - Check: Generated trivial token sequences
7. **tools/bench/coherence_scorer.py score** — Per-trigger verdict report: Record which metric thresholds reached degraded/degenerate, separately from final combined verdict
   - Payoff: Easier offline diagnosis
   - Check: Synthetic scores each crossing different rule
8. **tools/bench/coherence_scorer.py score** — Half-boundary repeat policy: Document and test ngrams spanning the midpoint versus fully contained windows
   - Payoff: Comparable late-repeat metric
   - Check: Short fictional repeated paragraph
9. **tools/bench/coherence_scorer.py loop_coverage** — Loop period tie rule: Specify which period reported when multiple periods explain equal coverage
   - Payoff: Stable benchmark diagnosis
   - Check: Synthetic repeated word sequence with nested periods
10. **tools/bench/coherence_scorer.py lexical** — Mixed-script sample metric: Track eligible lexical sample size distinctly when CJK or Latin words mixed
   - Payoff: Interpret lexical threshold on multilingual text
   - Check: Tiny bilingual fixture

Coverage note: 10 qualifying public proposals; bounded sample, no code changes or tests executed.
