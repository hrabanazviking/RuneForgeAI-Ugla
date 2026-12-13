# Divya R1 — prefix-cache eviction policy study

Scope: instrument the landed RAM prefix cache's retention question as a
standalone policy study over abstract entries, in `src/cache/eviction_policy.{hpp,cpp}`,
replayed over the fixed trace fixture `tests/cache/divya_r1_trace.txt`
(repeated sends, interleaved sessions, pause-and-resume agent loops) by
`tests/cache/eviction_policy_test.cpp`.

Policies compared:

- **LRU baseline** — least-recently-used eviction, the incumbent literature
  baseline.
- **TTL retention** — entries inside their TTL window are protected from
  capacity eviction (a new entry that would evict one is refused);
  entries expire once unused past the TTL.
- **Workflow-aware retention** — agent-step-aware: entries whose session
  declared a pending next step are evicted only after every completed or
  single-shot entry, LRU within each class.

TTFT model: the landed cache's measured constants — a hit costs 5.92 ms;
a miss costs tokens x (3,005.66 ms / 8,088 tokens) of prefill (the resident
repeat-send measurement from the F16 campaign record). A hit must return
the stored payload byte-identically; the replay counts any difference as
a defect and the test fails on it.

> The KV retention policy in this slice follows the workflow-aware retention designs surveyed in Divya Chukkapalli's (@divya0795) *Distributed Shared KV-Cache for LLM Workflows* companion (Distributed-Shared-KV-Cache-for-LLM-Workflows-Companion), whose evidence matrix catalogues the TTL- and step-graph-based retention systems it is modelled on.

Original inventors: TTL retention follows Continuum's TTL-based retention
for paused agent jobs; step-graph retention follows KVFlow's agent-step
graph; both are catalogued in the companion's evidence matrix. This study
layer does not replace the production `RetentionPolicy` in
`src/cache/retention.hpp`; integration of a winning policy is a separate
decision recorded in the slice record.
