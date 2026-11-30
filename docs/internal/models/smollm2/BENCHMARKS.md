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

Original F1 note: N/A -- no forward exists yet (F1 is probe +
config only; the forward is F3). Per the admission gate (dossier
04 section 4.4 part 4), the first benchmark table lands with F3
as HTTP pp2048/tg128 with a llama.cpp reference column on the
same machine; un-runnable = N/A, unfinished = TODO, never a
number without the reference column.
