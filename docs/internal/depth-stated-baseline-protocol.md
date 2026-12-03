# Depth-stated baseline protocol (F16-004)

Phase 0 of the Gufo F16 speed + robustness roadmap. Base:
`yrsa/our-gufo` @ 1266de51. This protocol governs every tg (token
generation) number produced by `gufo bench` from this slice on, and
any serve number it is compared against.

## The rule

A tg number is a result only if it carries all four of:

1. **Prompt depth** — the number of context tokens already in the KV
   cache when decode timing starts (d0, d512, ...). Depth is part of
   the row name, always, including d0: `tg128 @ d0`, never a bare
   `tg128`.
2. **Prompt construction** — how the prompt and the depth pre-fill
   were built: raw token ids vs chat-templated text, and which prompt
   set. `gufo bench` uses raw synthetic token ids (the bench token
   pattern, ids `(pos % 1000) + 100` on the Qwen driver); it never
   renders a chat template. Serve numbers must name their prompt set
   (e.g. the SEED set of the closed campaign's item 3).
3. **Generation length** — tokens generated per timed row (`tg128`
   means 128).
4. **Warm/cold state** — warm means model loaded, warmup run done,
   and the timed row starts from a restored depth snapshot; model
   load and depth pre-fill time are never inside a tg row. A cold
   number (first run after load, no warmup) must say so.

A number missing any of the four is not a result and must not be
quoted, compared, or banked.

## Why: the depth-0 artifact (closed campaign, item 3)

The closed speed + robustness campaign's item 3
(`serve-streamed-tg-gap.md`) found that the historical "bench fast,
serve slow" contrast was manufactured by depth: bench tg rows at
d0 called `Reset()` and generated from a 16-token prompt, while
serve always decodes at real prompt depth. Decode attention cost
grows ~linearly with depth, so a d0 bench row and a d1755 serve row
were never measuring the same thing. Bench and serve agreed once
depth was matched. Every comparison under this protocol is
depth-matched by construction.

## The bench mode: `--depth-curve`

```sh
gufo bench --model <GGUF> --depth-curve [-r N] [--speculative ...]
```

`--depth-curve` (F16-004) runs the protocol as one command:

- Depths are fixed to **0 / 512 / 2048 / 8192 / 24576**. The mode
  overrides `-d`; the context is pre-filled to each depth (snapshot
  taken once per depth, restored before every repetition) before
  decode timing starts.
- tg-only by default: unless `-p` is given explicitly, prompt (pp)
  rows are cleared — the curve is a decode curve. Generation length
  is `-n` (default 128).
- The run prints a `[Depth Curve]` header stating construction,
  generation length and warm state before the table, so the output
  file alone satisfies the rule above.
- Row names always state depth in every driver that formats rows
  through `MakeTestName` (Qwen, DeepSeek V4 Flash, Qwen3.8
  Flash-Next) and in the llama driver's `(d<depth>)` suffix, which
  already stated d0.

The equivalent explicit form remains available:
`-d 0,512,2048,8192,24576 -n 128`.

## Reference curve shape (the gate this mode must reproduce)

Source: closed campaign item 3, `serve-streamed-tg-gap.md`, bench
tg128 on the fixed build (the 2-to-8-position decode-attention load
window fix, now in this tree via 1266de51), Zen 4B IQ1_S
(`zen-4b.i1-IQ1_S.gguf`), raw synthetic tokens, warm:

| Depth | Before fix (t/s) | After fix (t/s) |
| --- | ---: | ---: |
| d0 | 41.0 | 68.5 |
| d512 | 28.2 | 51.0 |
| d1024 | 19.2 | 38.6 |
| d2048 | 11.4 | 27.4 |

The shape to match: monotone decline with depth, ~2.5x from d0 to
d2048 on the fixed build, with the d2048 row near ~27 t/s. The
protocol adds d8192 and d24576 rows, which extend the same decline;
no reference numbers exist for them yet.

## GPU leg: STAGED (2026-12-01)

At banking time the shared GPU was held by Yrsa's Skein E2B battery
(transient Ollama on :11437; its harness log had not reached
`E2B_ALL_DONE`), so per campaign discipline the curve run waits.
The code and this protocol are banked; the run is one command once
the battery is done and the flock is free:

```sh
cd ~/src/gufo-f16-p0
flock ~/src/.gufo-sr-gpu.lock ./build/gpu-test/gufo bench \
  --model ~/src/gufo-fixtures-models/zen/zen-4b.i1-IQ1_S.gguf \
  --depth-curve -r 3
```

(`build/gpu-test/` is the build tree produced in the F16-004 record;
any fresh build of this branch serves.) File the five tg
rows here, with the run's date and the binary's commit, and check
the shape against the reference table above: d0 and d2048 anchor
the comparison.

| Depth | tg128 (t/s) |
| --- | ---: |
| d0 | STAGED |
| d512 | STAGED |
| d2048 | STAGED |
| d8192 | STAGED |
| d24576 | STAGED |
