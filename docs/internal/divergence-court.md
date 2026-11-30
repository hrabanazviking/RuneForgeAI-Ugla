# Divergence court

How this fork judges a divergence between a candidate and its
reference. Adopted 2026-11-30 from Project Aesir's divergence court
(S-048, entries D-01 to D-16) as fork practice for kernel and model
campaigns (transfer roadmap T4). Aesir ran the pattern across nine
model families; this fork has already applied it informally — the
IQ2_S verdict and its re-grade revision, two comparator-artifact
catches, the IQ1_S not-clean grade, and D-03 carried open all appear
in [the 27B quality record](models/qwen3.8-27b/QUALITY.md). This page
makes that discipline the written rule. The verdict summary also
lives in [testing](testing.md#divergence-court); this page is the
full text.

## The rule

Every divergence recorded in a campaign — in a model's `QUALITY.md`,
`EXPERIMENTS.md` or `BENCHMARKS.md`, or in a gate record — gets a
written verdict from the class list below, or is carried open with
named re-open criteria. **No unexplained rows.** A row that says
"inconclusive" or "cause not established" without a class or a
re-open criterion is unfinished work, not a result.

## Verdict classes

- **Near-tie.** The candidate's argmax sits at teacher-forcing rank
  ≤2 against the reference distribution with a sub-logit gap. This
  is the faithful band: floating-point reassociation at that scale
  is not a defect. State the rank, the gap, and the scored-position
  count.
- **Comparator artifact.** The divergence is in the measuring
  instrument, not in either engine's maths. Named forms: template
  rendering (the comparator re-renders the prompt through a chat
  template — a different input), BOS rendering, backend mismatch
  (grading a CPU engine against a GPU comparator, or the reverse),
  and prompt-boundary step-0 effects. Check the comparator before
  suspecting the engine. Aesir's Zen "root cause #2" existed only
  because a comparator template-rendered the prompt; run raw, the
  reference reproduced the engine's trajectory token for token. This
  fork caught the same artifact twice: llama-cli's conversation
  mode wrapping raw grading prompts (T2b, and again in the T1 dense
  gate harness, which was fixed to llama-completion raw prompts
  before any verdict was taken from it).
- **File degeneracy.** The reference itself is degenerate on the
  artifact: a repetition attractor, a garbage attractor both engines
  fall into identically, or a filename that lies about the file's
  tensor census. The verdict names the degeneracy and the census or
  generation evidence for it. This fork's examples: the file named
  IQ2_S holds zero IQ2_S tensors (census before grading settled it);
  8 of 16 candidate references for the IQ2_S re-grade were rejected
  because the references themselves fell into verbatim repetition
  loops.
- **Site contention.** A wall-clock or timing divergence measured
  while the machine was shared, or that does not reproduce under
  controlled replay. Walls and timings under contention are not
  baselines. Where token ids agree and walls differ, the verdict is
  contention (Aesir D-14). A timing verdict in this class states
  what did and did not reproduce, and on which runs.
- **Engine defect.** The divergence is real and in the candidate.
  Under the house bug law it is fixed in the sweep that found it,
  and the verdict records the fix and its proof. Aesir's D-13 (the
  IQ scalar decode, ~90% of single-row IQ cost) was closed this way.
  This fork's example: the graph-decode online-attention kernel
  silently no-oped at head_dim 128, found by the dense-Qwen3 bisect
  and fixed in-sweep (see the silent-no-op audit below).
- **Carried open.** The evidence available cannot settle the row.
  The entry stays visible, names the measurement that would settle
  it, the artifact it must run on, and the outcome that would change
  the verdict. Aesir carried D-03, D-04, D-11 and D-15 this way;
  this fork carries D-03 (Oprius-i1 IQ1_S step-1 anomaly — the
  comparator-stability re-check cannot execute here because the
  fork has no llama-arch forward runner) and the IQ1_S coherence
  grade's expanded-battery re-open criterion.

A verdict of **not proven by construction** is a closing verdict,
not a carry: token-exact parity for IQ1_S is impossible because
ggml's own CPU and CUDA IQ1_S kernels disagree with each other
(Aesir S-029, court D-01). Sub-2-bit rungs are graded by coherence
instead — see [testing](testing.md#sub-2-bit-coherence-grading-iq1_s-class).

## Standing rules

- **Raw-oracle rule.** Never grade against a template-rendered
  comparator. The oracle runs the same artifact on the raw prompt;
  the oracle backend is recorded per row, and a CPU candidate is
  graded against a CPU comparator only.
- **No unexplained rows.** Every divergence gets a class or a named
  re-open criterion (above). "Not established" is a starting point
  for a court entry, never the entry itself.
- **Census before grading.** Filenames lie. Parse the artifact's
  tensor-type histogram and grade only files proven to carry genuine
  target-type tensors; record the census beside the verdict.
- **Silent-no-op audit.** Shape-specialized kernels are checked for
  telemetry-only fallbacks at every shape a new admission introduces
  (head_dim, interval, width). A kernel that silently no-ops on an
  unlisted shape converts a missing feature into corrupt output —
  worse than a load-time refusal, because every downstream number
  looks measured. The dense-Qwen3 head_dim-128 attention no-op is
  the standing example.
- **Verdicts as measured.** A verdict is recorded with the numbers
  as measured, never rounded up to a pass. A revision supersedes by
  addition, never by erasure: the original measurement stays in the
  record with its fixture and conditions, and the revision cites the
  re-open criterion it satisfies. The exemplar is the IQ2_S pair in
  the 27B quality record — NOT FAITHFUL at 90.2% (37/41) on the
  dense gate's fixture, then FAITHFUL at 97.5% (587/602) on the
  re-grade fixture the first verdict's own re-open criterion named;
  both entries stand.

## Worked example

The court's proof gate (roadmap T4) is the 27B quality record's
standing inconclusive entry: a coding maximum-token-pause comparison
of 138.43 → 155.87 ms with the outlier's cause recorded as "not
established". Its classification — **site contention**, with a named
re-open criterion — is filed as an appended court note on that entry
in [the 27B quality record](models/qwen3.8-27b/QUALITY.md), leaving
the original text untouched, per the verdicts-as-measured rule.
