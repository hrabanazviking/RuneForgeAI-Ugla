# K2 restore-trace collection — the operator half of the measurement

Yrsa, 2026-12-30. Companion to Saga's offline analyzer in
`tools/strix_restore_review/` (branch `saga/strix-restore-offline-20261230`).
Her contract (STRIX_RESTORE_BATTERY.md section 2) names the collection
"Yrsa's own approved trace collection" and ships no collector; this
directory is that collector, plus the receipt assembler that feeds her
analyzer. Her files are not modified by this slice.

**Live use is gated.** Nothing here has been run against a live tracefs.
Collection happens only inside the admitted K2 run: operator checks first
(owner not using the machine, headroom verified, one ~40 GiB fence, GTT
unchanged, <=30-minute battery), per Saga's contract section 2. The tools
below were proven offline only, against synthetic inputs and her
unmodified analyzer.

## collect_restore_trace.py

Drives an isolated ftrace instance under `<tracing-root>/instances/<name>`:

- sets the instance clock to `boot`, the tracer to `nop`, and generous
  per-CPU buffers;
- enables ONLY `workqueue:workqueue_execute_start` (the master events
  switch is zeroed first, so nothing else can ride along);
- never writes the root tracing instance, any other event, or any kernel
  parameter;
- `start`/`stop` subcommands (state file between them) or `run -- <cmd>`
  to bracket a workload directly.

At stop it reads the per-CPU buffer stats (`entries` / `overrun` /
`dropped events`) BEFORE copying the trace out. **Fail-closed:** if any
overrun or dropped-events counter is nonzero, no snapshot is emitted, the
exit code is nonzero, and the reason is printed; with the `start`/`stop`
pair the instance is left stopped in place for inspection (remove it with
`rmdir` when done). On success it writes the raw trace byte-for-byte and a
stats sidecar (`<out>.stats.json`): trace SHA-256, boot-clock window,
loss counters, per-CPU stats, and `timestamp_resolution_ns` (1000; ftrace
text timestamps are microsecond-resolution).

The tracing root defaults to `/sys/kernel/tracing` and is overridable
(`--root` / `STRIX_TRACING_ROOT`), which is how the test-suite exercises
the whole state machine against a synthetic tracefs tree.

## make_restore_receipt.py

Assembles one run's receipt JSON in exactly the field shape
`restore_report.py` requires (pinned by the `receipt()` helper in
`test_restore_report.py`):

- the six content SHA-256s are computed from the actual files the run
  manifest names (workload, model, runner, environment-except-factor,
  runtime, scope settings);
- the phase window and per-phase actual token counts come from the
  runner's phase log (load/prefill/decode, boot-clock ns);
- `peak_cgroup_bytes` is read from the fence cgroup's `memory.peak`;
- loss fields and `no_trace_gaps` are derived from the collector sidecar,
  never attested; run attestations (owner not using, fence verified, ...)
  are required operator inputs from the manifest, never invented;
- kernel build and GTT bytes are manifest inputs (E2 discovery facts).

**Fail-closed:** a completed receipt is refused over a lossy trace, a
missing attestation, or an out-of-envelope fence/peak. A failed run can
still be emitted with `complete=false` as evidence; the analyzer rejects
it as an arm, as it should.

Env semantics follows the analyzer's evidence class, not prose: the
receipt's `effective_env_semantics` is `unknown` or
`runtime-source-confirmed`. A manifest-supplied semantics statement for
one measured runtime build (e.g. GPU_PINNED_MIN_XFER_SIZE denominated in
MiB, proven from that build's installed libamdhip64.so.7, compiled default
128 MiB) is written verbatim to a semantics-receipt file whose SHA-256 is
carried as `runtime_semantics_receipt_sha256`. The descriptive text never
enters the enum field, and no claim is made about other builds.

## Offline proof

```
python3 -m unittest -v test_collect_restore_trace test_make_restore_receipt test_offline_proof
```

`test_offline_proof` fabricates a synthetic baseline+variant pair with
these tools (synthetic ftrace snapshots, fabricated collector stats) and
runs Saga's analyzer unmodified: a valid pair is accepted (paired rates
computed, load per-token rate null), and the same pair with the variant's
`lost_events` forced to 1 is rejected (exit 2, no stdout). Her five
analyzer tests must also pass in this tree:

```
cd ../strix_restore_review && python3 -m unittest -v test_restore_report
```

### Receipt schema 2 (review-only extension)
Set manifest schema to 2 for both arms of a newly admitted comparison. The optional pinned1 factor must carry pinned_env as the literal string 1 and env_before_hip_init as true; baseline has no variable. Both require the same nonempty installed-runtime semantics statement, hashed by the receipt builder and compared offline. Use exact matching loaded runtime and workload evidence. Schema 1 remains the default for historical baseline/pinned65536/coarser receipts; never regenerate or relabel a completed run to change its factor. No collection changes or new workload authorization are part of this extension.
