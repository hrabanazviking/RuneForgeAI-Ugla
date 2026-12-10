# 07 — Scheduling and Continuous Batching Across the Three Engines

A scheduler decides, repeatedly and under memory pressure, whose tokens run
next. The three engines' schedulers look almost nothing alike — a lane
membership builder (NInfer), a token-budget allocator (vLLM), and a serial
loop with a verify window that declines to be a scheduler at all (Strata) —
yet they are solving the same equations with different constants: decode
latency is user-visible and must never starve; prefill is throughput work
that must not poison decode; memory is finite and allocation must never fail
mid-step; and the CPU cost of deciding must not exceed the GPU time it
organises. This volume compares the mechanisms: membership vs budget,
chunked prefill, preemption, async overlap, batch slots and groups, verify
windows as batching, and the single-user counter-argument.

## 1. The unit of scheduling

- **NInfer: the lane and the round.** A fixed array of resident lanes; per
  round, three membership lists are built — decode, control, prefill
  (`build_round_membership`, `build_control_membership`,
  `build_prefill_membership` in `src/runtime/engine/scheduler.h`) — each lane
  carrying a budget (`RoundBudget` of remaining tokens; `PrefillGrant` of
  prefill tokens this round). The scheduler's own header scopes it:
  "Membership and fairness only. Native stores own every physical
  reservation." Membership vectors are preallocated to capacity and cleared
  per round; fairness is lane order plus budgets; a recovery-pending lane is
  limited to exactly 1 token so recovery cannot monopolise a round.
- **vLLM: the token budget and the step.** Each step, `Scheduler.schedule()`
  walks running requests first (decode priority), granting each its needed
  tokens, then spends the remaining `max_num_batched_tokens` budget on
  waiting prefills. The output is a typed `SchedulerOutput` in which running
  requests appear as cached deltas (`CachedRequestData`) and new requests in
  full (`NewRequestData`) — the contract itself is shaped to keep per-step
  CPU and IPC cost sublinear in batch size.
- **Strata: the window and the conversation.** One serial decode thread per
  request; the "batch" is the speculative verify window (up to
  `STRATA_VERIFY_MAX_T` rows), and multi-sequence serving is layered on as
  batch slots and batch groups (§6). Adaptation and cache maintenance are
  scheduled *between* windows, optionally on a helper thread, so maintenance
  never blocks a token.

The deep difference: NInfer and vLLM schedule *across requests* (their scarce
resource is shared GPU time among tenants), while Strata schedules *across
time within one request* (its scarce resource is one user's latency, and its
parallelism lives inside layers — GPU kernels plus the CPU expert pool).

## 2. Continuous batching, strictly defined

Continuous (iteration-level) batching means the batch is re-formed at every
step: finished requests leave immediately, waiting requests join immediately,
and no request waits for a batch boundary. Both NInfer (per round, from lane
readiness — `is_decode_ready()`) and vLLM (per step, from the queues) do this
in the strict sense. The mechanism that makes it cheap is the same in both:
**the per-step batch description is data, not work** — preallocated
membership vectors cleared per round (NInfer), a persistent GPU input batch
updated in place with deltas (vLLM's `input_batch.py`/`block_table.py`).
Engines that rebuild batch structures per step in an allocating language pay
the scheduler's cost twice: once to decide, once to describe.

Strata's slots are the honest exception that proves the rule: with N slots,
each slot's window runs through the same kernels with per-slot state; slots
do not dynamically re-form a joint batch except in batch-group mode, where
grouping is static per group. For a desktop engine whose realistic
concurrency is 1–4, static grouping captures most of the benefit at a
fraction of the machinery — a judgement Volume 12 revisits for Ugla's own
serving shape.

## 3. Chunked prefill and interference control

A long prompt is a latency bomb for concurrent decoders: unchunked, a 32K
prefill monopolises the engine for its whole duration. All three engines
chunk; they differ in chunk governance.

- **vLLM** derives chunking from the token budget itself: prefill gets what
  decode does not spend, so chunk size is an emergent property of load — at
  high decode load chunks shrink automatically. A mid-prefill request
  carries `num_computed_tokens` and allocates KV blocks incrementally;
  prefix hits shrink the remaining prefill before chunking begins.
  `WaitingPrefillEstimator` lets admission weigh queueing delay explicitly.
- **NInfer** uses an explicit grant: `engine.prefill_chunk` (multiple of 128;
  4096 default on Qwen4/GLM/Inkling2/offload paths, 1024 elsewhere) caps each
  lane's per-round prefill, and the `PrefillGrant` in the membership list is
  the enforcement point. Its published long-prefill figure (260,107 tokens,
  7,009.8 tok/s prefill, 37.14 s TTFT — the project's own) is achieved as ~64
  granted chunks interleaved with decode rounds. Chunk boundaries are also
  hybrid-state boundaries: the chunked GDN recurrence form exists precisely
  so a chunk has a well-defined state-in/state-out.
- **Strata** chunks at up to 8,192 tokens with a host-memory planner choosing
  chunk/ring sizes from page-cache size, drive class, and link speed
  (`STRATA_PREFILL_HOST_PLAN`) — because in its file-tier regime the chunk
  size is an *I/O* decision as much as a latency one. Interference control is
  by yielding: `prefill_yield.hpp` lets decode interleave between chunks,
  and periodic prompt checkpoints make a yielded (or interrupted) prefill
  resumable in identical chunks.

Rule of thumb distilled: chunk size should be set by whichever is scarcer —
decode latency headroom (serving engines) or I/O/compute overlap (tiered
engines) — and the grant must be enforced in the same structure that builds
the step, not by a side throttle.

## 4. Admission and capacity: deciding before committing

Both serving engines refuse to discover capacity by failure. NInfer plans
capacity at startup (weights → execution resources → context pool remainder,
512 MiB default headroom) and admits a lane only when the pool assessment
says the trajectory fits or can be made to fit by reclaim/maintenance.
vLLM profiles peak workspace at startup, sizes the block pool from
`gpu_memory_utilization` minus a watermark, and allocates all-or-nothing per
scheduling decision — the property that makes its preemption deadlock-free.
Strata's admission is a *fit verdict* (`strata-device` planner prints
FITS/does-not-fit; `min_free_vram_mib` gates lazy load; idle unload returns
the machine) — capacity as a user-facing answer rather than a runtime
surprise. Three styles, one principle: **the time to learn you cannot serve
a request is before its first token, and the mechanism is arithmetic over
planned sizes, not an allocation exception.**

## 5. Preemption: the scheduler's other half

Covered mechanically in Volume 05 §8; the scheduling view adds two points.
First, ordering: NInfer's pressure ladder (reclaim cached prefixes →
maintenance → pause cheapest-to-restore) means preemption is the *last*
resort, and its victims are chosen by a recovery-cost model, not by arrival
order. vLLM preempts lowest-priority-first by whole request and recomputes —
simpler, and made cheap by its own prefix cache. Second, interaction with
speculation and structure: preempted or paused requests in NInfer keep exact
state (pool records + replay records), so resume is lossless; vLLM's
recompute is lossy only in time. Strata, again, declines the problem:
parking a conversation *is* its preemption, done at turn boundaries by the
user's own behaviour. An adopter should notice that preemption policy is
downstream of state representation — you can only pause cheaply what you can
checkpoint cheaply (Volume 05 §5).

## 6. Batch slots, batch groups, and verify windows

Three "batch" shapes coexist in Strata and deserve separation, because
conflating them confuses every cross-engine comparison:

- A **verify window** batches *one request's candidate futures*: rows share
  the request's KV and the model's weights, and all but the accepted prefix
  are discarded. Its economics are bandwidth economics (weights read once
  for the window).
- **Batch slots** batch *independent requests* through shared kernels with
  per-slot state — on Metal, slots swap buffer *contents* because cached
  dispatches point at fixed buffers (`window.cpp`: `run_slots`,
  `slot_copy`, `activate`). Its economics are fixed-cost amortisation
  (launches, dense layers).
- **Batch groups** merge slots into one wider window (up to the compiled
  `STRATA_VERIFY_MAX_T` = 64 on Blackwell, documented as "four pipelined
  groups of 16 slots = 64 slots on a four-card split"), capturing both
  economics at once at the price of coupling the slots' pacing.

vLLM's steps unify all three shapes in one structure (a step may contain
decode rows, prefill chunks, and speculative rows from many requests, all
under one token budget), and NInfer's rounds do the same across lanes with
widths W=1..16 per lane for verification. The unified step is more machinery;
the separated shapes are more honest about their costs. For a local engine,
Volume 12 recommends Strata's separation with NInfer's grant discipline.

## 7. Async scheduling and overlap

The scheduler's own CPU cost becomes the bottleneck exactly when batch sizes
grow — vLLM measured this into its design: the async scheduler
(`sched/async_scheduler.py`) runs one step ahead, scheduling step N+1 while
the GPU executes step N and outputs of N−1 are processed, speculatively
assuming running requests continue. Combined with the process split
(EngineCore separate from workers) and delta IPC, the GPU's next launch is
ideally always ready before the current kernel finishes. Microbatching
(`ubatching.py`) extends the overlap *within* a step for pipeline/data
parallel setups. NInfer achieves the same end by different means: a single
execution thread owns everything, host work per round is preallocated-vector
bookkeeping, and graph replay collapses the launch stream — there is little
CPU cost left to hide. Strata hides its maintenance cost instead (adapt-async
helper thread; I/O prefetch threads; the decode timing breakdown separates
`adapt wait` so accidental synchronisation is visible). The principle is
portable even when the mechanisms are not: **profile the scheduler as a
component with its own budget, and give every non-trivial CPU cost a place to
run that is not the critical path.**

## 8. Auxiliary budgets: grammars, encoders, transfers

A modern scheduler allocates more than tokens. vLLM's scheduler jointly
budgets grammar compilation (structured output compiled ahead for waiting
requests; `GrammarOutput` rides the step only when ready), encoder work
(`MultiModalBudget`, so image encoding cannot silently consume the text
budget), encoder cache, KV-connector transfer state, and speculative draft
grants — in one pass, so the worker never receives an infeasible step.
NInfer's control membership is the same idea in miniature (admission-side
work, speculative control, state transitions get their own membership class
rather than stealing decode rounds). The lesson generalises: any work that
can stall a step must be either budgeted by the scheduler or banished from
the step's path — there is no third option that survives production.

## 9. What is deliberately absent, and why it matters

Strata has no priority classes, no preempt-and-recompute, no continuous
batching in the strict sense — checked, and consistent with its product: the
machinery would tax the single user's latency it exists to minimise. vLLM
has no per-request cost model for preemption (priority + recompute suffice
at fleet scale) and no restore path (swap machinery was deliberately kept
out of the worker). NInfer has no priority classes or SLA tiers (lane order
+ budgets are its fairness), no prefill/decode disaggregation (chunking +
grants are its interference control; vLLM's disaggregation via KV connectors
is the fleet-scale alternative), and no request migration. Reading absences
is as important as reading mechanisms: each marks a place where an engine's
authors measured a feature's cost against its product shape and declined.
Volume 12 applies the same discipline to Ugla — several celebrated
mechanisms are declined there, with reasons.

## 10. A worked interference example

Make chunked prefill concrete. Consider a serving step budget of 8,192
tokens (vLLM terms) with 24 running decoders. Decode claims 24 tokens;
7,168 tokens of budget remain for prefill in that step, so a 32K prompt
advances in roughly five steps while decoders never wait longer than one
step's duration for their next token. Remove chunking and the same prompt
either monopolises a whole step sequence (decoders stall for the full
prefill — at 2,000 tok/s prefill throughput, a 32K prompt is a ~16-second
decode freeze) or is itself stalled behind a "fair" batching rule. NInfer's
grant form reaches the same place from the lane side: a 4,096-token grant
per round means the prompt's per-round footprint is bounded regardless of
how many lanes are decoding, and its published 260K-token prefill runs as
~64 interleaved grants. Strata's yield form bounds it from the prompt side:
the prompt itself pauses between chunks. Three mechanisms, one invariant —
**no single request's prefill may delay another request's next token by
more than one bounded quantum** — and the quantum is a named, tunable number
in every implementation. Schedulers that cannot state their quantum do not
have one; they have a hope.

The dual example is decode starvation by maintenance. Strata's timing
breakdown (`adapt wait + verify + commit/emit + draft + adapt join + other`)
exists because its expert-cache adaptation originally ran on the decode
thread's path; moving swaps to a helper thread (`--adapt-async`) and joining
between windows made the cost visible and bounded. vLLM's grammar
compilation and NInfer's control membership are the same lesson in other
dress: *every* recurring non-token cost — cache maintenance, grammar
compilation, cost-model refits, checkpoint writes — must be assigned to a
budgeted membership class, a helper thread, or the between-steps gap, and
the assignment should be auditable from the timing breakdown. When a local
engine's decode rate jitters, the cause is almost never the kernel; it is an
unbudgeted guest on the critical path.
