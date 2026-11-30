# SmolLM2-1.7B benchmarks

F3 update (2026-11-30): the CPU forward exists (F3_RECORD.md), so
the in-process baseline is measured -- see BASELINE.md for the
full record (IQ2_M pp 0.166 / tg 0.167 tok/s; IQ1_S pp 0.476 /
tg 0.459 tok/s; llama-bench reference column pp128 2530.30 /
tg32 105.65 t/s, backend as reported by the tool: Vulkan, ngl 0).
The HTTP pp2048/tg128 leg remains TODO: no llama serve path
exists yet (the text driver refuses by name pending the smollm
tokenizer parity corpus), so there is no side instance to bench
-- unfinished = TODO, never a number without the reference
column. (The F1-era text below is kept as history.)

F4 update (2026-11-30): the GPU surface + tokenizer + drivers
landed (F4_RECORD.md). In-process bench (gufo bench, GPU, warm):
IQ2_M pp2048 149.24 / tg128 58.84 t/s at d0; IQ1_S pp2048 144.83 /
tg128 61.30 t/s at d0; d8192 spot in BASELINE.md. The HTTP leg is
still not landed: the server requires a `create` runner factory
(llama registers none; the refusal is on F4's record with the
loader's source citation). No HTTP number is claimed.

Original F1 note: N/A -- no forward exists yet (F1 is probe +
config only; the forward is F3). Per the admission gate (dossier
04 section 4.4 part 4), the first benchmark table lands with F3
as HTTP pp2048/tg128 with a llama.cpp reference column on the
same machine; un-runnable = N/A, unfinished = TODO, never a
number without the reference column.

F5 update (2026-11-30): the TextModelRunner landed and gate (d)'s
HTTP column is measured (F5_RECORD.md). Side instance, spare port
18097, -j 2, greedy; pp from TTFT on a 2040-token prompt, tg from
the following 127 streamed tokens (the dense gate's method,
stated as such):

| File | HTTP pp2048 (t/s) | HTTP tg128 (t/s) | in-process pp2048/tg128 (F4) |
|---|---|---|---|
| IQ2_M | 148.29 | 58.85 | 149.24 / 58.84 |
| IQ1_S | 146.79 | 62.91 | 144.83 / 61.30 |

Reference columns (same machine, same files, llama-bench build
dd6b945, backends named per column): IQ2_M -- Vulkan ngl 0
pp128 2530.30 / tg32 105.65 (F3); CPU 16 threads pp128 1156.32 /
tg32 107.21 (F5). IQ1_S -- Vulkan ngl 0 pp128 2547.69 / tg32
131.76 (F5); CPU 16 threads pp128 1151.84 / tg32 127.60 (F5).
The HTTP and in-process columns agree within noise: the serve
path adds no measurable overhead at this scale. pp still trails
the reference columns by the named prefill pocket (BASELINE.md).
