# TTFT_DELTA.md — F16-170 TTFT by prompt length, integrated tree vs Phase 0 baseline

**Slice:** F16-170 (Phase 10 — Serve path & integration).
**Tree:** Ugla main @ `a57dd3c0b8a4b605e8232bc3df9afaf45e9298b0`
(integrated tree as-is; banked slices F16-167/168/169 are NOT in
this main yet — stated plainly, the measurement is of main).
**Machine:** purpleraider (ROG Flow Z13, gfx1151), 2026-12-10 EST.
**Fixture:** E4B F16 rung
`/home/volmarr/models/gufo/gemma4-e4b-heretic-housetuned.F16.gguf`,
sha256 `b1945ca2bf4b1855059ddf761e435379b165463edc0028d529674132e18bf8f3`.
**Binary:** `build-gpu/gufo` sha256
`20d299a801af98bbd990737951fa7c6245ca058bbede8f476d0f59c8f2bc171c`.

## Method

Side serve instance only (port 18774, context 40960,
`--cache-ram-bytes off`, `--think off`, `--speculative off`,
server `-t 0 -s 42`, `GUFO_KV_CACHE_TYPE=f16`), never the
resident. TTFT = client wall from request send to the first
SSE chunk carrying generated text, streamed `/v1/completions`,
greedy, seed 42, `max_tokens 8`; median of 3 reps per length.
The server's own `timings.prompt_ms` is recorded beside it and
tracks the client TTFT within ~3 ms at every length (client
TTFT = prompt_ms + first-token decode + transport). Prompts
are whole-sentence filler calibrated on the serve's own
completion-usage counts (the F16-169 construction); the
admitted prompt-token count is stated per row — whole-sentence
granularity lands at-or-just-above target. `cache_n = 0` in
every rep: the RAM prefix cache is off, so every cell is a
full cold prefill (repeat-prompt TTFT with the cache on is
F16-166's ground: 936.0 -> 2.3 ms at 2,476 tokens). One
non-streamed cross-check request per length agrees with the
streamed rows (server prompt_ms within noise). All runs under
the GPU flock, one job at a time; evidence
`~/src/gufo-f16-bench/ttft170/` (`probe.py` sha256
`ef0b804d86fd27270fc39a4fd4f1fb642760425b662adb768a8d08c9320493b0`,
`probe_results.txt`, `serve_ttft.log`, `probe_state.txt`).

## The TTFT table (integrated tree)

| Target | Admitted tok | Client TTFT median (ms) | Reps (ms) | Server prompt_ms median | Effective prefill (tok/s) |
|---:|---:|---:|---|---:|---:|
| 512 | 516 | 211.83 | 211.88 / 211.50 / 211.83 | 210.86 | 2,447 |
| 1024 | 1,034 | 367.34 | 367.34 / 371.75 / 367.25 | 366.85 | 2,819 |
| 2048 | 2,056 | 765.15 | 768.98 / 764.58 / 765.15 | 764.01 | 2,691 |
| 4096 | 4,100 | 1,553.09 | 1556.05 / 1553.00 / 1553.09 | 1,551.64 | 2,642 |
| 8192 | 8,202 | 3,233.82 | 3235.05 / 3228.60 / 3233.82 | 3,232.06 | 2,538 |
| 16384 | 16,392 | 7,053.60 | 7053.60 / 7047.38 / 7055.16 | 7,051.63 | 2,325 |
| 24576 | 24,582 | 11,448.94 | 11445.99 / 11448.94 / 11463.00 | 11,446.61 | 2,148 |
| 32768 | 32,772 | 16,416.54 | 16402.01 / 16417.42 / 16416.54 | 16,413.86 | 1,997 |

Every length in the roadmap's 512-32768 range ran; none was
unrunnable at context 40960. Rep spread is < 0.5% at every
length. Shape: the effective prefill rate peaks at 1024
(2,819 tok/s) and declines monotonically to 1,997 tok/s at
32768 (-29% across the range) — the long-length attention
slope, named here rather than averaged away.

## Delta vs the Phase 0 baseline

The Phase 0 baseline (BASELINE_TABLE.md section 3, tree
1266de51) carries bench-mode prefill rates (in-process,
`-n 1`, d0 warm), not serve TTFT; its implied TTFT at a
length is length / pp-rate. The E4B F16 fixture has no
baseline bench row — it was load-blocked on the as-is tree
except through the serve harness, where F16-028 measured it
(see the same-fixture anchor below). The comparison the
roadmap asks for is therefore cross-fixture at the matched
lengths, and it is stated that way.

Implied baseline TTFT (ms) vs this table's client TTFT:

| Length | Zen IQ3_XXS (control) implied | Delta | Zen IQ1_S implied | Delta | SmolLM2 IQ2_M implied | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 405.6 | **-47.8%** | 410.9 | -48.4% | 2,314.8 | -90.8% |
| 2048 | 1,224.2 | **-37.5%** | 1,231.0 | -37.8% | 11,667.5 | -93.4% |
| 4096 | 3,014.4 | **-48.5%** | 3,035.1 | -48.8% | 39,343.0 | -96.1% |
| 8192 | 8,404.3 | **-61.5%** | 8,587.1 | -62.3% | 129,558.8 | -97.5% |

**Same-fixture anchor (E4B F16, serve harness both sides):**
F16-028 on the Phase-0-era stack measured the long prompt
(6,323 tok) at TTFT 2,498.9 ms (prefill 2,542.14 tok/s).
Interpolating this table's curve at 6,323 tokens gives
~2,464 ms — **-1.4%, unchanged within noise** at that point
(interpolation between the measured 4,100 and 8,202 rows,
stated as such). F16-165's integrated-tree long row (3,473
tok, TTFT 1.320 s) sits on this table's curve (interpolated
~1,317 ms), cross-checking the method.

**Lengths with no baseline cell — named:** BASELINE_TABLE
section 3 carries only 512 / 2048 / 4096 / 8192. The 1024,
16384, 24576 and 32768 rows above have no Phase 0 cell to
delta against; no baseline value is interpolated or
invented for them. Their current-tree values stand as the
record F16-174's final table will be judged beside.

## Slower lengths — named

**None.** At every length where a Phase 0 baseline cell
exists (512 / 2048 / 4096 / 8192), the integrated tree's
serve TTFT is faster than every baseline fixture row's
implied TTFT — by 37.5-61.5% against the Zen control rung,
more against the other Zen rung and the llama-family rows.
Against the one same-fixture Phase-0 serve point (F16-028,
6,323 tok) the current tree is flat (-1.4% interpolated,
within noise): the Phase 5 prefill gains show up in TTFT
against the baseline table, and no length regressed against
any baseline on record.

## Gate verdict: F16-170 PASS

TTFT table complete for 512-32768 (all eight lengths
measured for real on the integrated tree, each cell traced
to `probe_results.txt`), deltas filed against the Phase 0
baseline at every matched length, slower lengths named
(none), no-baseline lengths named (1024 / 16384 / 24576 /
32768). Measurement-only slice: no engine code changed.
