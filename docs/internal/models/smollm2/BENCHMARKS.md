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
