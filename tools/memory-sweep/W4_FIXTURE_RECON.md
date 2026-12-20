# W4 — Fixture + Tokenization Recon for M5 Acceptance Sweep (MC9)

- Worker: W4, MC9 crew (Ugla Memory Campaign, M5 staging). Host: purpleraider (`/home/volmarr`), verified from disk 2026-12-18.
- Method: read-only `ls`/`cat`/`grep`/`wc`/`sha256sum`/`stat`, one light `llama-tokenize` invocation on a 31-byte string, and a stdlib-Python GGUF header parse (metadata only, no tensor data read). No engine runs, no model loads, no builds, no GPU work. The quarantined `heretic-ple-off.MALFORMED.gguf` was never touched (it does not even appear in the `/mnt/vault/models/gguf/` listing read for this recon).
- Artifact under test: `/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf` — 59,402,710,752 bytes (`stat`), GGUF v3, 882 tensors, 70 metadata entries (header parse, this session; census matches `qwen4/c4-evidence/fixtures.md` §1.1).

## 1. How the house counts tokens for THIS model — the headline finding

**There is no working standalone llama.cpp token counter for this model, and the historical soak counts were made with the WRONG model's tokenizer. The only correct counter is Gufo's own `QwenTokenizer`, fed from the GGUF's embedded vocabulary.**

### 1.1 The tokenizer is GGUF-embedded (proven from the header)

Stdlib parse of the Q8_0 header (this session) returned:

- `general.architecture = qwen4exp`, `general.name = Qwen4 35b A3B Heretic`
- `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen4`
- `tokenizer.ggml.tokens`: string array, length **248,320**
- `tokenizer.ggml.token_type`: length 248,320; `tokenizer.ggml.merges`: string array, length **247,587**
- `tokenizer.ggml.eos_token_id`, `tokenizer.ggml.padding_token_id`, `tokenizer.ggml.add_bos_token`, `tokenizer.ggml.add_eos_token`, `tokenizer.chat_template` all present.

So: byte-level BPE (gpt2 model), Qwen4 pre-tokenizer, vocab 248,320 — fully self-contained in the file's 11,005,152-byte header region (header size asserted in `qwen4/q4-013/make_corrupt.py`, per `qwen4/c4-evidence/fixtures.md` §1.2). No external `tokenizer.json` for this model exists on the box: `find /mnt/vault/models -iname '*token*'` returned only Chroma and Viking-Successor tokenizer files, and the HF hub cache (`/mnt/vault/models/hf/hub/`) holds only `models--Qwen--Qwen2.5-0.5B-Instruct` — a different model, NOT a valid counter for this one.

### 1.2 The in-repo tokenizer implementation (the house counter)

- `~/src/gufo-q4-060/src/families/qwen/text/tokenizer.hpp` — `gufo::tokenization::QwenTokenizer`, "Deterministic … Qwen BPE Tokenizer"; `CreateFromGguf(const core::GgufReader&)` "extract[s] vocabulary and merges from GGUF metadata"; `Encode(text, TokenizerOptions{add_bos=false, add_eos=false, parse_special_tokens=true})`. Implementation: `tokenizer.cpp` beside it.
- In-engine use: `qwen4/q4-060-draft/long_context_soak_test.cpp` lines 146-155 — `model->Tokenize("The capital of France is Paris. …")`, the unit repeated and truncated to exactly `kSync = 1,048,512` tokens. This is the Q4-060 soak's depth stream: **token-exact by construction, because it repeats a tokenized unit and resizes the token vector, never text.**
- Standalone-ish probe: `~/src/gufo-q4-060/tests/families/qwen/qwen4exp/reference_probe.cpp` — opens the GGUF with `GgufReader::OpenFile` (mmap), `ModelWeights::Bind`, `QwenTokenizer::CreateFromGguf`, prints `prompt tokens (%zu): <ids>`, and `--tokenize-only` returns before any model step (source lines 78-165 read this session). Caveat: no built `reference_probe` binary was found on disk (`find` over `gufo-q4-060/build` and the bench tree returned only the q4-001 upstream-wt source copy and `q4-029/reference_probe_run.log`). Using it requires a build — out of W4's scope, flagged for the M5 staging crew.
- Tokenization goldens for regression: `~/src/gufo-dev/tests/fixtures/tokenization/` — `qwen-corpus.json` (1,872 B, family `qwen35`), `qwen-chat-corpus.json` (4,060 B), `qwen3_split_goldens.json` (5,709 B). Small-string cases only; no long-context counts.

### 1.3 What does NOT work — llama-tokenize fails on this file (proven)

Command run this session (31-byte input, 0.46 s, no model load):

```
printf 'The capital of France is Paris.' | /home/volmarr/ai/llama.cpp/build/bin/llama-tokenize -m /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf --stdin
→ llama_model_load: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'
→ error: could not load model from file
```

The installed llama.cpp build (binary dated Nov 11) does not know the `qwen4` pre-tokenizer. Any M5 fixture counted with llama.cpp against this GGUF is impossible, full stop.

### 1.4 How earlier soaks actually counted — wrong-tokenizer, nominal sizes

- `~/src/gufo-sr8-soak/gen_prompt.py` (1.6 KB, the generator for prompt12k/24k/31k and, by pattern, soak146's 49k/64k): its `TOK` argv is `llama-tokenize -m /home/volmarr/src/gufo-fixtures-models/ministral3/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --stdin` — **Ministral-3's tokenizer**, counting tokens as occurrences of `" -> "` in llama-tokenize output, binary-searching record count (14 iterations, lo=10, hi=4000) to approach the target. The file names are therefore *Ministral-token nominal*, not exact for any other model.
- Cross-check against the served model (Gemma-4 E4B in those soaks): `soak146/results.jsonl` records `prompt49k.txt` as **49,362 prompt_tokens** via `/v1/completions` and **49,375** via `/v1/chat/completions`; `prompt64k.txt` as 64,721 / 64,734. Two lessons baked into §3: (i) nominal ≠ exact — off by ~+360/+720 from the name even for the soak's own model; (ii) **chat adds exactly 13 template tokens** over raw completions in both cases — M5 must fix one canonical surface (recommendation: raw `/v1/completions`, no chat template).
- The server-reported `usage.prompt_tokens` is the in-service ground truth the soak clients already record (`soak146/soak_client146.py` lines 12-21: posts to `/v1/chat/completions` and `/v1/completions`, stores `prompt_tokens` per leg in `results.jsonl`). For M5 it is the verification oracle, not the generator counter (it requires a served model — an engine run, outside fixture generation).
- Python side: system `python3` on purpleraider has **no** `gguf`, `transformers`, or `tokenizers` module (imports attempted this session, all ModuleNotFoundError). The repo's own pure-Python GGUF reader exists at `~/src/gufo-q4-060/tools/gufo/gguf.py` ("GGUF metadata and dequantization helpers for independent model oracles", mmap-based) — it can read the embedded tokens/merges arrays, but ships no BPE encoder; writing one is new code, not a found tool.

### 1.5 Exact token-count method for M5 (recommendation)

1. **Generator-side counter (offline, exact):** a small count-only harness linking the repo's existing `QwenTokenizer::CreateFromGguf` + `GgufReader` — the `reference_probe.cpp --tokenize-only` pattern (§1.2). It mmaps the GGUF and reads only the ~11 MB header/vocab; it does not load tensors, allocate KV, or touch the GPU. Exact command once built (binary name/path to be fixed by the staging crew at build time — none exists on disk today):
   `reference_probe --model /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf --tokenize-only --prompt "$(cat fixture.txt)"` → parse the `prompt tokens (N):` line. For fixture-scale inputs (500k tokens ≈ 2 MB text) a file-input variant is preferable to argv; that is a staging-crew tweak to the probe, not new tokenizer code.
2. **Sweep-side verification (authoritative):** the M5 runner records `usage.prompt_tokens` from raw `/v1/completions` for every leg (soak_client146.py pattern) and the manifest (§3.4) is only closed when server count == generator count == target, exactly.
3. **Forbidden counters for this model:** `llama-tokenize` against the Q8_0 GGUF (fails, §1.3); `llama-tokenize` against any other model's GGUF (Ministral/Gemma/Stories — wrong vocab, §1.4); HF Qwen2.5 tokenizer in the hub cache (wrong model).

## 2. Existing prompt corpora / fixtures inventory

### 2.1 The survey-record soak family (the direct ancestors of the M5 fixtures)

Generator: `~/src/gufo-sr8-soak/gen_prompt.py` — fully synthetic, license-clean house text: a fixed head ("The following is a long archive of survey records. Read it carefully; you will be asked about one specific record afterwards."), then `Record i:` lines cycling 20 marker words (AMBER, BASALT, CINDER, DUNE, EMBER, FJORD, GRANITE, HARROW, IVORY, JUNIPER, KESTREL, LARCH, MAGNET, NICKEL, ONYX, PEBBLE, QUARTZ, ROWAN, SABLE, TUNDRA) as `WORD-(1000+i)`, day `i%28+1`, fixed tail question asking for Record 7's marker (answer HARROW-1007). Deterministic: no RNG anywhere in the script — output is a pure function of the record-count argument. Sizes below verified this session (`wc -c` + `sha256sum`):

| File | Bytes | sha256 | Nominal tokens (Ministral) | Served tokens (recorded) |
|---|---|---|---|---|
| `~/src/gufo-sr8-soak/prompt_short.txt` | 148 | b499a9c84b392414755487f51117f3113cef751cb3ba3491519da87b8ce762c0 | — | — |
| `~/src/gufo-sr8-soak/prompt12k.txt` | 48,685 | 2de6cf89a5327502b8e8a4dce1fb24eaa7f2633bbbaccf12988c84231e5b67e9 | 12k | (mid12 legs, soak146) |
| `~/src/gufo-sr8-soak/prompt24k.txt` | 96,674 | 5e018aa61dc948e8c484636b0f0b1e709fbe5f4b40166b004b50aa109aa5d871 | 24k | 24,221 raw / 24,234 chat (soak145 Gemma) |
| `~/src/gufo-sr8-soak/prompt31k.txt` | 124,613 | 2b683cc1d304febe0b7a9065b2a70d77dbf5a62c4cc1d56befa1a36fcec4a327 | 31k | — |
| `~/src/gufo-f16-bench/soak146/prompt49k.txt` | 196,276 | 9c8bdbbeacbd5f0c6f9ec8c0884aeef8f7d934755690a72afd5d6a2a0269473c | 49k | 49,362 raw / 49,375 chat |
| `~/src/gufo-f16-bench/soak146/prompt64k.txt` | 255,963 | 3c682cc073edb14a4f16d6bda084906b5136cf5cf1ad870f3dda70288e91aa71 | 64k | 64,721 raw / 64,734 chat |

Hashes for the soak146 pair and sr8 pair are cross-verified against `soak146/manifest.log` lines 8-11 (recorded 2026-12-08) — identical. Consumers: `soak146/run_soak146.sh` + `soak_client146.py`; `gufo-sr8-soak/sequence.json` + `driver.py` (alternating short/deep/mid legs — the house down/up-ramp pattern, §3.3). soak145 holds the same family for Gemma (results.jsonl, raw/ outputs).

**Reuse verdict:** the *text pattern* is ideal for M5 (deterministic, self-checking oracle marker, ~4.0 bytes/token for this text under both Ministral and Gemma counts: 196,276 B / 49,362 tok ≈ 3.98). The *files* are not reusable as M5 fixtures: their counts are nominal under a foreign tokenizer and will differ under the Qwen4 tokenizer by an amount nobody has measured yet (first staging task: count prompt64k.txt with the §1.5 harness and record the delta).

### 2.2 In-engine repeated-unit depth stream (Q4-060)

`q4-060-draft/long_context_soak_test.cpp`: no file fixture at all — one sentence unit ("The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. ") tokenized in-engine, repeated and truncated at token level to 1,048,512. Exact at any target by construction, but exists only inside a C++ test that loads the full model — a pattern to copy (§3.2), not a fixture to reuse.

### 2.3 Small prompt sets (not long-context material)

- `~/src/gufo-f16-bench/qwen4/q4-045/prompts.txt` (1,749 B): TSV of named short prompts with target lengths 64/96 (`fixed`, `repetition`, `broad-factual`, `broad-code`, …). Short-leg material only.
- `~/src/gufo-f16-bench/heal188/prompt_help.txt` (3,702 B), `gem08/prompt_repeat.txt` (10,202 B), `c5-reg027/prompt.txt`: single-purpose bench prompts, ≤10 KB.
- `~/src/gufo-f16-bench/loop01/gen_fixture.jsonl`, `fidelity_fixture.jsonl`, `fixture/`: generation-fidelity fixtures, not prompt corpora.
- Repo tests/fixtures (`~/src/gufo-dev/tests/fixtures/tokenization/`, §1.2): tokenization goldens only.

### 2.4 Negative result

No existing fixture on the box is token-exact for Qwen4-35B-A3B-Heretic at any size, and nothing exists above 64k nominal. The 32k/128k/262k/500k M5 fixtures must be generated new. Nothing larger than prompt64k.txt (255,963 B) exists in the soak family.

## 3. Fixture-generation design for M5 (32k / 128k / 262k / 500k + down-ramp)

### 3.1 Source text — two approved options, one recommended

- **RECOMMENDED — synthetic survey records (the house pattern, §2.1).** Pure function of an integer record count; zero license surface (generated in-house, 20-word marker list from gen_prompt.py); carries a built-in retrieval oracle (Record 7 → HARROW-1007, the exact marker soak145/146 already assert on: `marker_in`/`marker_exact` in soak_client146.py). No external text needed at any size: 500k tokens ≈ 12,600 records ≈ 2.0 MB at the measured ~3.98 B/tok ratio (ratio to be re-measured under the Qwen4 tokenizer on first generation).
- **ALTERNATIVE — repo docs as filler.** `~/src/gufo-q4-060/docs/` is 9.7 MB plus a 48 KB README (du, this session) — house-authored, license-clean, enough raw text for a 500k fixture (~2 MB needed). Downsides vs the synthetic pattern: no oracle marker, token density varies by file, and concatenation order must itself be specified to stay deterministic. Use only if M5 wants naturalistic text; if used, pin the file list + order in the manifest.
- Not used: `/usr/share/dict/words` exists (wordlist only — no prose structure, poor BPE realism); no Gutenberg/Shakespeare corpus was found on the box (`find ~ -iname '*gutenberg*' -o -iname '*shakespeare*'` empty) — do not plan on public-domain downloads for a deterministic offline fixture.

### 3.2 Hitting the target EXACTLY — trim at token level, never by binary search alone

gen_prompt.py's binary search only *approaches* the target (its own output: 49k nominal → 49,362 served). M5 needs exact. Procedure per target T ∈ {32768, 131072, 262144, 500000}:

1. Generate survey-record text with record count estimated from the measured Qwen4 B/tok ratio, deliberately overshooting T by ~200 tokens (count with the §1.5 harness).
2. Encode the full text once with `QwenTokenizer::Encode` (add_bos=false, add_eos=false — the TokenizerOptions defaults in tokenizer.hpp; BOS/EOS policy must be stated in the manifest because the served count must use the same policy).
3. Truncate the **token vector** to exactly T (the Q4-060 pattern, long_context_soak_test.cpp lines 152-155), then `Decode` the truncated vector back to text and write THAT text as the fixture. Re-encode the written file and assert count == T before hashing. (Truncation may cut mid-record; that is fine — the oracle Record 7 sits at the head, and the tail question is appended as step 4.)
4. Oracle tail accounting: if the sweep wants the closing question inside the T budget, reserve it: build body to T − count(tail) tokens, then append the tail text (head + question from gen_prompt.py, target_rec=7) and assert the total is exactly T. State in the manifest whether T includes the tail (`oracle_tail_included: true/false`) — soak146's files include head+tail inside their nominal counts.
5. Determinism/seeding: the generator has no RNG; the "seed" is the parameter tuple (generator git blob / script sha256, record-count, target T, marker word list, target_rec=7). Record all of it in the manifest. Regeneration must reproduce the fixture sha256 bit-exactly; the staging crew verifies by regenerating into a scratch dir and diffing hashes (never overwriting the banked fixture).

### 3.3 Down-ramp sequence

House precedent is interleaving, not a separate corpus: `gufo-sr8-soak/sequence.json` and `soak146/run_soak146.sh` SEQ both alternate short legs between deep legs (short → deep49 → short → deep64 → short → mid12 → …), and soak146's `drift.tsv` samples RSS/MemAvailable after every leg. M5 down-ramp design: reuse the SAME four fixture files in descending order with short-leg interleaves — `500k → short → 262k → short → 128k → short → 32k → short` — where `short` is a newly counted Qwen4-exact small fixture (recommend 128 tokens, same survey pattern, oracle-bearing). No separate down-ramp files are needed; the sequence lives in the sweep runner as a JSON leg list in the sequence.json format ([path, max_tokens, kind] triples). This tests KV/session release on the way down against byte-identical inputs on the way up.

### 3.4 File layout + manifest format

```
~/src/gufo-f16-bench/memory-campaign/mc9/fixtures/
  gen_fixtures.py            # adapted from ~/src/gufo-sr8-soak/gen_prompt.py; counter = §1.5 harness, not llama-tokenize
  prompt_032768.txt          # exactly 32,768 Qwen4 tokens
  prompt_131072.txt
  prompt_262144.txt          # = native context kNative (long_context_soak_test.cpp line 90)
  prompt_500000.txt
  prompt_short0128.txt       # down-ramp interleave leg
  manifest.json
  manifest.sha256            # sha256sum output over every file above (soak146 manifest.log convention)
```

`manifest.json` — one object per fixture (field names follow soak146/results.jsonl usage):

```json
{
  "model": "/mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf",
  "model_bytes": 59402710752,
  "tokenizer": {"source": "GGUF-embedded tokenizer.ggml.*", "vocab": 248320, "merges": 247587, "pre": "qwen4", "counter": "gufo QwenTokenizer::CreateFromGguf (reference_probe --tokenize-only)", "add_bos": false, "add_eos": false},
  "generator": {"script": "gen_fixtures.py", "script_sha256": "<sha256>", "derived_from": "/home/volmarr/src/gufo-sr8-soak/gen_prompt.py", "seed_params": {"target_rec": 7, "oracle_marker": "HARROW-1007"}},
  "fixtures": [
    {"file": "prompt_262144.txt", "target_tokens": 262144, "counted_tokens": 262144, "count_method": "offline QwenTokenizer encode of final written file", "bytes": 0, "sha256": "<sha256>", "records": 0, "oracle_tail_included": true, "server_verified_tokens": null}
  ]
}
```

`server_verified_tokens` starts null and is filled by the M5 runner from raw `/v1/completions` `usage.prompt_tokens` on first use; a fixture is *accepted* only when counted == server_verified == target. The 262,144 file doubles as the native-depth leg (kNative=262144 in the Q4-060 soak); 500,000 sits between native and the 1,048,512 YaRN leg — no fixture at 1M is requested or designed here.

## 4. Risks / open items for the staging crew

1. **No built count-only binary exists.** Building `reference_probe` (or a file-input variant) is a build step — explicitly outside W4's read-only scope. Until it exists, NO exact Qwen4 count can be produced offline; do not substitute llama-tokenize/Ministral counts and label them exact.
2. **Chat vs raw delta:** +13 tokens observed for Gemma chat template (soak146 results). Qwen4's own chat-template delta is unmeasured; M5's canonical surface must be fixed (raw completions recommended) or every target is ambiguous by that delta.
3. **First-measurement task:** count the existing prompt64k.txt under the Qwen4 tokenizer and record the delta vs its 64k name in the manifest — this calibrates the B/tok ratio used in §3.2 step 1.
4. `reference_probe` also calls `ModelWeights::Bind` before tokenizing (source read, §1.2) — confirm at build time that Bind is metadata/mmap-only in the tokenize-only path; if it is not, split the harness to `GgufReader` + `CreateFromGguf` only.
