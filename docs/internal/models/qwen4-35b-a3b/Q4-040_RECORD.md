# Q4-040 RECORD — MTP sidecar acquisition + bind

Tree: 34c8b153 (pristine base; record-only branch `yrsa/q4-040-bind-run`).
Bench dir ~/src/gufo-f16-bench/qwen4/q4-040/ (SCOPE.md + c4-evidence/
q4-040-sidecar.md hold the acquisition record). Bind executed by the
release coordinator 2026-12-18 under Volmarr's release order (~05:02 EST).

Artifact: /mnt/vault/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf,
2,006,805,984 B, sha256
09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6 —
verified against models.lock.json three times (acquisition, pre/post
reboot, and again in-run at 08:10 EST). Trunk:
Qwen4-35B-A3B-Heretic-Q8_0.gguf (sha256 ea8d8436…).

## Attempt 1 — the stock CLI road is blocked at base (evidenced)

`gufo bench --model <Heretic> --speculative mtp --mtp-model <sidecar> -v`
with the C6 baseline build's binary (pure 34c8b153), flock-held,
2026-12-18 07:48:18–07:49:06 EST (bind.log): failed in 167 ms with

    Error creating Qwen3.8-Flash-Next model: unsupported Qwen3.8-Flash-Next kernel geometry

Cause, from source at 34c8b153: ext::ProbeTextProvider returns the FIRST
provider whose probe_gguf claims the file. ProbeFlashNextGguf claims any
GGUF with architecture "qwen4exp" whose expert tensors fit its format
list; it never checks embedding_length. The two engines sharing the
"qwen4exp" arch are discriminated by width — flash_next is 2560-wide,
Qwen4-35B-A3B is 2048-wide (ProbeQwen4Gguf's own comment says so, and it
requires embedding_length == 2048; the Heretic file's is 2048 per C8's
census). Registered ahead of the qwen4 provider, flash_next claims every
2048-wide qwen4exp file, and its Create then rejects the geometry. Bench,
prompt and serve all probe identically and the CLI has no provider
override flag, so at base the generic CLI cannot reach the qwen4exp
driver for this file at all. Filed as a base defect for the owning crews
(probe discrimination); the bind verdict below is taken on the production
engine path the drivers themselves call.

## Attempt 2 — engine-level bind (the verdict)

Harness q4_040_bind (bench dir; Q4-032 DEFER-include pattern) built in
the pristine worktree ~/src/gufo-q4-040 @ 34c8b153, driving
qwen4exp Model::Load with mtp_model_path = the sidecar and
max_draft_tokens = 7 — the same Model::Load -> ResolveMtpPath ->
Open+BindMtp -> MtpMatches path the bench/prompt drivers use.
Flock-held run, 2026-12-18 08:10:30–08:11:21 EST (bind-engine.log):

    load=ok has_mtp=1 has_dflash2=0
    generated=32 cycles=12 drafted=27 accepted=20 lookup=0 lookup_accepted=0
    text= Paris. The capital of Germany is Berlin. The capital of Italy is
          Rome. The capital of Spain is Madrid. The capital of Portugal is
          Lisbon. The capital
    BIND=PASS

MtpMatches passes (all compared geometry fields equal, as the header
evidence predicted), BindMtp succeeds, and the bound drafter generates:
27 drafted, 20 accepted (74%) over 12 speculative cycles, producing
exactly the Q4-032 baseline continuation of the fixed prompt.

## Verdict

Q4-040 COMPLETE — the sidecar binds and drafts on the Heretic trunk.
Q4-041 grades this acceptance (20/27 over the fixed prompt's 32 tokens)
against the Q4-039 floor. The CLI probe-misrouting defect is recorded
above for C9/records; it does not block the Phase 5 road, whose runs go
through the engine path.
