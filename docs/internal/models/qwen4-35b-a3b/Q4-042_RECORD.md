# Q4-042 RECORD — In-file NextN road: VERDICT CLOSED (no such artifact)

- Coordinator: C4-R3 (Phase 5 continuation; keeper tick 2026-12-18 ~09:58 EST)
- Host: purpleraider only. Record-only slice (verdict slice, Q4-040/Q4-041 pattern).
- Worktree: ~/src/gufo-q4-042, branch yrsa/q4-042-nextn-verdict, based on integrated main 07b6058823f62f8902147c364b85ce779a6d500c (Qwen4 40/72; Q4-039+Q4-040 integrated, Q4-041 banked record-only at 8f5693a3).
- Bench dir: ~/src/gufo-f16-bench/qwen4/q4-042/ (SCOPE.md); evidence: ~/src/gufo-f16-bench/qwen4/c4-evidence/q4-042-nextn.md (Crew C4, 2026-12-18).
- Banking hold lifted: Q4-039, Q4-040 and Q4-041 are all banked, so roadmap order reaches Q4-042.

## Verdict (re-verified from disk by C4-R3, 2026-12-18 ~10:00 EST)

**Q4-042 VERDICT — In-file NextN road: CLOSED (no such artifact), 2026-12-18.**

Fresh header parse this session (inspect_gguf_full.py in c4-evidence/, purpleraider):
- Campaign artifact /mnt/vault/models/gguf/Qwen4-35B-A3B-Heretic-Q8_0.gguf: 59402710752 bytes (stat), GGUF v3, n_tensors=882, n_kv=70, qwen4exp.block_count=40 (blocks 0-39 only).
- Tensors whose name contains nextn: 0 of 882. Tensors/keys containing mtp: 0. Metadata keys containing nextn: 0 of 70 — in particular NO qwen4exp.nextn_predict_layers key. Full parse output grep -ci nextn = 0, grep -ci mtp = 0 (C4-R3 run, /tmp/q42-trunk.txt).
- general.base_model.0: name "Qwen4 35B A3B", organization "Qwen", repo_url https://huggingface.co/Qwen/Qwen4-35B-A3B — names no NextN sibling. Trunk SHA-256 pinned in evidence: ea8d8436010048759950f20954f78be20a5fea315982053ec70a0609f214a0ab (not re-hashed this run; 59 GB trunk already pinned twice this campaign).
- The only NextN weights on this machine live in a SEPARATE file: /mnt/vault/models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf, 2006805984 bytes, sha256 09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6 (re-verified by C4-R3 sha256sum this session). Fresh parse: n_tensors=32, n_kv=53, qwen4exp.nextn_predict_layers=1, 6 nextn tensor suffixes (blk.40.nextn.eh_proj/enorm/hc_head_down/hc_head_norm/hc_head_up/hnorm). A separate file is not an in-file road — that is the sidecar road already covered by Q4-040 (download/pin) and Q4-041 (grading, banked, verdict: gates PASS, acceptance above floor, speculated t/s 90.38 below the Q4-039 lookup floor 134.3).
- Engine is not the blocker (per C4 evidence §4, fork @34c8b153): qwen4exp config reads nextn_predict_layers and falls back to GgufReader::HasMtpTensors(); qwen4exp_engine carries the full NextN/MTP consumption path (27 nextn hits incl. MtpHead). Given an in-file NextN GGUF, the engine would consume it. None exists for this model in any reachable source.

## Re-open condition
Upstream models.lock.json (upstream-wt @3a21d3c3) and the Qwen4 README document the Unsloth UD-Q4_K_XL / UD-Q8_K_XL shards (HF unsloth/Qwen4-35B-A3B-GGUF, revision 400b9113d44de8dfb8541a690aebbeaf8f597d3b; shard pins in the evidence file) as carrying a built-in MTP block. Those are a different, non-Heretic artifact, are not present on purpleraider, and their in-file nextn content was not verified from disk. If those shards are ever brought in and a header parse confirms in-file nextn tensors, Q4-042 re-opens as a grading slice (grade as Q4-041) against them. Until then the in-file NextN road is CLOSED and NextN grading proceeds only via the sidecar road (Q4-041).

## What was NOT done
No grading run (no artifact to grade), no downloads, no code changes, no push to main. This record awaits its Phase 6 integration rehearsal like its predecessors.

## Founder-gated items untouched
F16-183, F16-182 (resident PID 1259867 gufo-main serve llm port 18100 running throughout; never touched), Qwen4 fine-tune.
