# Divya R8 — Heuristic-first serve scheduling; learned scheduling only against that baseline

> The scheduling evaluation protocol in this slice — myopic heuristic baselines first, any learned policy admitted only on a statistically significant live-engine win — follows the claims-to-experiments method of Divya Chukkapalli's (@divya0795) *DRL Cloud Scheduling* companion (drl-cloud-scheduling-companion), whose DeepRM re-benchmark established the baseline discipline applied here.

Original inventor systems credited as well: continuous batching is **Orca**'s design (Yu et al., OSDI 2022), productised by **vLLM**; shortest-job-first is the classic flow-time-optimal myopic rule; the learned challenger follows **DeepRM** (Mao et al., HotNets 2016), the system the companion re-benchmarked. The Divya credit never claims Divya wrote or endorsed Ugla code.

## What already existed (verified on base main)

- The production `sched::Policy` chooses the next work *unit* among already-admitted resident requests (prefill chunk vs decode round, Sarathi-style splitting). It holds no request state and performs **no admission ordering** — its queues arrive "in service order", decided by the caller.
- R4's mixed-workload gate drives that Policy for per-class latency; it orders no admissions and compares no admission policies.
- F16-171 located the real serve's fairness failure **at admission**: short-stream TTFT inflation 4.67x under a long stream, because the serve serialises sessions, and filed a scheduling-slice recommendation from that evidence.

## What this slice builds

`src/sched/admission_policy.hpp/.cpp` (in `gufo_sched`, beside R4's `mixed_workload`): a deterministic discrete-event **admission layer** —

- **FIFO** and **Packer-class** (largest estimated service first): the companion's weak baselines.
- **SJF**: shortest estimated service first, correctly myopic (arrived, waiting requests only — the companion's claim C1 discipline).
- **SJF-Affinity** (the banked heuristic): SJF on *remaining* service — estimated service minus the prefill a resident shared prefix already covers — with ties broken by larger resident prefix. This is the single-node shadow of prefix-aware routing (study §2.13): admit the request whose prefix is resident first. The prefix cache is modelled as an LRU resident set of shared-prefix groups (R1's baseline policy class).
- **LearnedLinear challenger**: a learned linear score over [bias, service, resident-prefill-saved, wait, prompt length], trained by deterministic hill-climbing on training seeds only, admitted to the gate solely under the companion's protocol (pre-registered paired tests, disjoint eval seeds, simulation evidence labelled as such).

Cost constants are R4's, sourced from the campaign record in `mixed_workload.hpp`: prefill 1676.84 tok/s (F16-006 census), decode 54 tok/s midpoint (F16-012).

## Gate

`tests/sched/admission_policy_test.cpp` (ctest `sched_admission_policy_test`) carries the pre-registered criteria C1–C6 in its header: baseline separation, the heuristic's paired-significance win over both weak baselines, affinity's added value over plain SJF, byte-identical outputs under every policy, the §2.8 fairness fixture (heavy vs light client, Jain index reported), and the challenger protocol — the challenger banks as an improvement only on a statistically significant win over SJF-Affinity; the companion's corrected result (REINFORCE ties a correct SJF) is the expected bar, stated in advance, and a challenger loss is a valid bankable result.

This gate is an admission-order model: it prices *order*, it is not a token-level engine simulation, and per the companion's sim-to-real finding (simulation gains inflate 1.7x–3.4x) its numbers are gate evidence for the ordering, not a live-engine speed claim. Wiring the winning order into the production serve path is a separate slice.
