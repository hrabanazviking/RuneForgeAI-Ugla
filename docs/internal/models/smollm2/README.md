# SmolLM2-1.7B (llama family) implementation notes

Developer detail behind the [public model page](../../../models/smollm2.md).
[Census](CENSUS.md) - [F1 record](F1_RECORD.md) -
[Benchmarks](BENCHMARKS.md) - [Quality](QUALITY.md) -
[Experiments](EXPERIMENTS.md) - [ROCm](ROCM.md)

First artifact of the llama family. F1 state (2026-11-30): census +
probe + config skeleton banked; weights binding (F2) and forward (F3)
not yet implemented -- the extension claims llama GGUFs and refuses
by name past the probe. Not servable.
