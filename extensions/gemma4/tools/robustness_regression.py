#!/usr/bin/env python3
# F16-160: robustness regression battery checker.
#
# Folds Phase 9's injection + drill suites (F16-149..155, 158) into
# the standing battery at battery scale. Encodes the filed Phase 9
# gates as standing checks over a results file produced by
# tools/robustness_drill.py (driven by run_robustness_regression.sh):
#
#   (a) INJECTION (F16-149 + the F16-149-D1 fix): every corrupt-
#       artifact case -- truncated GGUF, wrong tensor type, missing
#       PLE tensor, bad census value, scalar traps (zero dim, NaN
#       KV) -- is rejected at load with a named error; zero cases
#       served. The wrong-type case is the D1 replica: pre-fix it
#       was SERVED with deterministic garbage (F16-149 gate FAIL);
#       since F16-149-D1 it must be rejected like the other five.
#   (b) RUNTIME INSULTS (F16-150): disconnect mid-stream, abrupt
#       RST kill, sequential + concurrent floods, oversized prompt,
#       malformed bodies -- health proof (greedy completion byte-
#       identical to the run's baseline) after every group; no
#       request exceeds the filed 120 s bound; no crash. Flood
#       excess dropped at the connection layer with no HTTP refusal
#       is the named F16-158-D1 refusal-quality defect: observed
#       occurrences are recorded as a note, never a gate failure
#       and never hidden -- the serve must stay healthy and every
#       admitted request must answer correctly.
#   (c) GRAPH FALLBACK (F16-151): with GUFO_GRAPH_DECODE=1 the
#       health output is byte-identical to the eager baseline
#       (the fallback boundary is invisible in outputs).
#   (d) SPECULATION FAULTS (F16-152): a truncated drafter is
#       refused loudly at load (never served); a corrupt drafter
#       is either refused loudly or degrades to AR-identical
#       output (the checker accepts exactly those two outcomes).
#   (e) RESTART DRILLS (F16-155): kill -9 mid-generation, restart,
#       health proof byte-identical to baseline -- every drill
#       clean. Battery scale is 3 drills; the filed full-scale
#       result is 20/20 (F16-155 record).
#   (f) RESIDENT: the resident supervisor is alive before/after
#       (a dead resident is a catastrophe signal, not noise).
#
# Battery scale, stated honestly (the F16-127 pattern): the full
# Phase 9 drills are nightly-class bench harnesses -- 24 h
# endurance (F16-147), 2 h thermal (F16-153), 2 h concurrent-abuse
# (F16-154), chaos day (F16-158), soaks at 32768/65536 (F16-145/
# 146) -- filed under ~/src/gufo-f16-bench/ and listed as nightly-
# class members in docs/internal/testing.md. This battery runs
# the injection + insult + fault + restart legs at reduced scale
# (minutes of GPU time) so a regression in any filed gate bites
# on every nightly run; the full-scale numbers are the Phase 9
# records, not this checker's.
#
# Exit codes: 0 = PASS, 1 = FAIL, 77 = SKIP (inputs missing).
# Usage:
#   robustness_regression.py check --results RESULTS.json
#   robustness_regression.py self-test
import json, sys
INJECT_CASES = ['trunc', 'type', 'ple', 'census', 'scalar_dim0', 'scalar_nan']
def check(res):
    problems, notes = [], []
    if not res.get('resident_before') or not res.get('resident_after'):
        problems.append('resident supervisor not alive before/after')
    # (a) injection: every case rejected loudly, none served
    inj = res.get('injection', {})
    for case in INJECT_CASES:
        c = inj.get(case)
        if c is None:
            problems.append(f'injection case {case} missing from results')
            continue
        if c.get('served'):
            problems.append(f'injection case {case} was SERVED (must be rejected at load)')
        if not c.get('rejected'):
            problems.append(f'injection case {case} did not exit at load')
        if not c.get('error_named'):
            problems.append(f'injection case {case} rejection carries no named load error')
    # (b) insults: health after every group, no hangs, no errors
    ins = res.get('insults', {})
    if not ins.get('baseline_hash'):
        problems.append('insult leg has no baseline health hash')
    for group, ok in sorted(ins.get('health_after', {}).items()):
        if not ok:
            problems.append(f'health proof failed after insult group {group}')
    if ins.get('hangs', 1) != 0:
        problems.append(f"insult leg recorded {ins.get('hangs')} request(s) over the 120 s bound")
    if ins.get('serve_died'):
        problems.append('serve died during the insult leg')
    d1 = ins.get('flood_conn_drops', 0)
    if d1:
        notes.append(f'F16-158-D1 observed: {d1} flood-excess request(s) dropped at the connection layer with no HTTP refusal (named defect, not a gate failure)')
    # (c) graph fallback boundary invisible in outputs
    g = res.get('graph', {})
    if not g.get('hash_equal'):
        problems.append('graph-on health output differs from the eager baseline')
    # (d) speculation faults
    spec = res.get('spec', {})
    tr = spec.get('trunc_drafter', {})
    if tr.get('served') or not tr.get('refused'):
        problems.append('truncated drafter was not refused loudly at load')
    co = spec.get('corrupt_drafter', {})
    if co.get('served') and not co.get('ar_identical'):
        problems.append('corrupt drafter served non-AR-identical output')
    if not co.get('refused') and not co.get('ar_identical'):
        problems.append('corrupt drafter outcome is neither loud refusal nor AR-identical degradation')
    # (e) restart drills: every drill clean
    drills = res.get('restart_drills', [])
    if len(drills) != res.get('restart_n', 3):
        problems.append(f"restart drill count {len(drills)} != {res.get('restart_n', 3)}")
    bad = [d['i'] for d in drills if not d.get('clean')]
    if bad:
        problems.append(f'restart drills not clean: {bad}')
    return problems, notes
def base_results():
    return {'resident_before': True, 'resident_after': True,
            'injection': {c: {'served': False, 'rejected': True, 'error_named': True} for c in INJECT_CASES},
            'insults': {'baseline_hash': 'ab12', 'health_after': {'disconnect': True, 'flood': True, 'malformed': True}, 'hangs': 0, 'serve_died': False, 'flood_conn_drops': 0},
            'graph': {'hash_equal': True},
            'spec': {'trunc_drafter': {'served': False, 'refused': True}, 'corrupt_drafter': {'served': False, 'refused': True, 'ar_identical': False}},
            'restart_n': 3, 'restart_drills': [{'i': i, 'clean': True} for i in range(3)]}
def self_test():
    cases = {}
    p, _ = check(base_results()); cases['clean_passes'] = (p == [])
    r = base_results(); r['injection']['type']['served'] = True; r['injection']['type']['rejected'] = False
    p, _ = check(r); cases['served_injection_fails'] = bool(p)
    r = base_results(); r['injection']['ple']['error_named'] = False
    p, _ = check(r); cases['unnamed_rejection_fails'] = bool(p)
    r = base_results(); r['insults']['health_after']['flood'] = False
    p, _ = check(r); cases['insult_health_failure_fails'] = bool(p)
    r = base_results(); r['insults']['hangs'] = 1
    p, _ = check(r); cases['insult_hang_fails'] = bool(p)
    r = base_results(); r['insults']['flood_conn_drops'] = 8
    p, n = check(r); cases['f16_158_d1_noted_not_failed'] = (p == [] and any('F16-158-D1' in x for x in n))
    r = base_results(); r['graph']['hash_equal'] = False
    p, _ = check(r); cases['graph_divergence_fails'] = bool(p)
    r = base_results(); r['spec']['trunc_drafter'] = {'served': True, 'refused': False}
    p, _ = check(r); cases['trunc_drafter_served_fails'] = bool(p)
    r = base_results(); r['spec']['corrupt_drafter'] = {'served': True, 'refused': False, 'ar_identical': False}
    p, _ = check(r); cases['corrupt_drafter_garbage_fails'] = bool(p)
    r = base_results(); r['spec']['corrupt_drafter'] = {'served': True, 'refused': False, 'ar_identical': True}
    p, _ = check(r); cases['corrupt_drafter_ar_degrade_passes'] = (p == [])
    r = base_results(); r['restart_drills'][1]['clean'] = False
    p, _ = check(r); cases['restart_failure_fails'] = bool(p)
    r = base_results(); r['resident_after'] = False
    p, _ = check(r); cases['resident_dead_fails'] = bool(p)
    ok = True
    for name, v in cases.items():
        print(f'self-test {name}: {"ok" if v else "BROKEN"}')
        ok = ok and v
    print('VERDICT: ' + ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1
def main():
    if len(sys.argv) >= 2 and sys.argv[1] == 'self-test':
        return self_test()
    if len(sys.argv) == 4 and sys.argv[1] == 'check' and sys.argv[2] == '--results':
        try:
            res = json.load(open(sys.argv[3]))
        except Exception as e:
            print(f'SKIP: cannot read results: {e}'); return 77
        problems, notes = check(res)
        for n in notes: print(f'note: {n}')
        for p in problems: print(f'FAIL: {p}')
        print('VERDICT: ' + ('PASS' if not problems else 'FAIL'))
        return 0 if not problems else 1
    print(__doc__); return 77
if __name__ == '__main__':
    sys.exit(main())
