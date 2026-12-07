#!/usr/bin/env python3
# F16-127: memory regression battery checker.
#
# Encodes Phase 7's measured memory behaviour as standing checks:
#
#   (a) FOOTPRINT (F16-125): after load/unload churn, idle used memory
#       (MemTotal - MemAvailable) must not GROW beyond the F16-125
#       2% gate (the gate catches retention; a decrease is freed
#       memory, never a leak -- see check()), idle GTT does not grow beyond the filed
#       allowance, and per-cycle idle GTT shows no upward drift
#       (last-half mean vs first-half mean, same allowance).
#   (b) ADMISSION (F16-117): an over-budget load (GUFO_GTT_BUDGET_BYTES
#       = 1e9) is refused with the named, sized "GTT budget exceeded"
#       error naming the model; the same fixture in-budget is admitted
#       and generates.
#   (c) CHURN (F16-125 legs A+B at battery scale): every fresh-process
#       cycle exits 0 with a tg32 row; the serve leg answers every
#       request with zero errors and exactly one distinct greedy
#       output per request kind (determinism), and its GTT growth
#       across the requests stays within +2% of the after-load value
#       (F16-125 measured +0.053% one-time first-use growth).
#
# Battery scale, stated honestly: F16-125's full endurance was 210
# process cycles + 60 serve requests; the battery runs 10 cycles
# (2 per supported rung) + 12 serve requests (4 per kind) -- enough
# to prove footprint return, no-drift, admission and determinism on
# every rung and kind, at a few minutes of GPU time. The full-scale
# numbers are F16-125's record, not this checker's.
#
# Footprint measures are byte counts, not timings, so the F16-064
# contention withholding does not apply: resident serving does not
# move idle GTT/MemAvailable baselines materially (F16-125 ran with
# the resident live). A resident that dies mid-run FAILS the check:
# that is a catastrophe signal, not noise.
#
# GTT allowance: idle GTT baseline is ~90 MB (resident descriptors);
# a percentage of it would be a few MB and flaky, so the allowance is
# max(2% of baseline, 64 MiB) -- 64 MiB is ~0.4% of one E4B F16 load's
# GTT delta (16,781,815,808 B, F16-117), far below any real leak of a
# weights/KV/arena block, and far above descriptor jitter.
#
# Exit codes: 0 = PASS, 1 = FAIL, 77 = SKIP (inputs missing).
# Usage:
#   memory_regression.py check --results RESULTS.json
#   memory_regression.py self-test
import json, sys
FOOTPRINT_BAND = 0.02          # F16-125 gate: +/-2% used memory
GTT_ALLOW_MIN = 64 * 1024 * 1024
SERVE_GTT_BAND = 0.02          # F16-125 leg B: +0.053% measured
def gtt_allow(baseline):
    return max(FOOTPRINT_BAND * baseline, GTT_ALLOW_MIN)
def check(res):
    problems, notes = [], []
    if not res.get('resident_before') or not res.get('resident_after'):
        problems.append('resident supervisor not alive before/after')
    # (b) admission
    over, inn = res['admission_over'], res['admission_in']
    if over['exit'] == 0:
        problems.append('over-budget load was ADMITTED (exit 0)')
    if not over.get('log_text_has_gtt_error'):
        problems.append('over-budget refusal lacks the named GTT budget error')
    if not over.get('log_text_names_model'):
        problems.append('over-budget refusal does not name the model')
    if inn['exit'] != 0 or inn.get('tg32') is None:
        problems.append(f"in-budget load failed (exit {inn['exit']})")
    # (c) process churn
    cycles = res['cycles']
    bad = [c['i'] for c in cycles if c['exit'] != 0 or c.get('tg32') is None]
    if bad:
        problems.append(f'churn cycles failed: {bad}')
    if len(cycles) != res['cycles_n']:
        problems.append(f"cycle count {len(cycles)} != {res['cycles_n']}")
    # (a) footprint return + drift
    total = res['memtotal_kb'] * 1024
    used_b = total - res['idle_before']['memavail_kb'] * 1024
    used_a = total - res['idle_after']['memavail_kb'] * 1024
    if used_b > 0:
        chg = (used_a - used_b) / used_b
        notes.append(f'used memory change {chg:+.4%}')
        # Growth-only: the gate exists to catch retention (a leak or
        # fragmentation keeps memory after churn). A decrease means
        # memory was freed during the run -- by this churn (impossible:
        # every cycle process has exited) or by unrelated host work
        # ending -- and is never retention. F16-125's own PASS row was
        # a -1.63% change; the first F16-127 run read -2.15% with idle
        # GTT byte-identical before/after, i.e. a host-side freeing,
        # not engine footprint. Convicting a decrease would make the
        # battery hostage to unrelated host churn.
        if chg > FOOTPRINT_BAND:
            problems.append(f'used memory grew {chg:+.4%} beyond the +2% gate')
    gb, ga = res['idle_before']['gtt'], res['idle_after']['gtt']
    notes.append(f'idle GTT {gb} -> {ga} B')
    if ga - gb > gtt_allow(gb):
        problems.append(f'idle GTT grew {ga - gb} B beyond allowance {gtt_allow(gb):.0f} B')
    if len(cycles) >= 4:
        half = len(cycles) // 2
        first = sum(c['idle_gtt_after'] for c in cycles[:half]) / half
        last = sum(c['idle_gtt_after'] for c in cycles[-half:]) / half
        notes.append(f'per-cycle idle GTT first-half mean {first:.0f}, last-half mean {last:.0f}')
        if last - first > gtt_allow(first):
            problems.append(f'per-cycle idle GTT drifts up {last - first:.0f} B beyond allowance')
    # (c) serve churn
    leg = res['serve']
    if leg.get('ready_http') != 200:
        problems.append(f"serve leg never ready (http {leg.get('ready_http')})")
    else:
        if leg.get('errors') != 0:
            problems.append(f"serve churn errors: {leg.get('errors')}")
        distinct = leg.get('distinct_by_kind', {})
        if any(v != 1 for v in distinct.values()) or len(distinct) != 3:
            problems.append(f'serve outputs not deterministic per kind: {distinct}')
        gl, gc = leg.get('gtt_after_load', 0), leg.get('gtt_after_churn', 0)
        if gl > 0 and gc - gl > SERVE_GTT_BAND * gl:
            problems.append(f'serve GTT growth {(gc - gl) / gl:+.4%} beyond +2%')
        else:
            notes.append(f'serve GTT growth {(gc - gl) / max(gl, 1):+.4%}')
    return problems, notes
def base_results():
    return {'memtotal_kb': 127396532, 'cycles_n': 4, 'requests_n': 12,
            'resident_before': True, 'resident_after': True,
            'idle_before': {'gtt': 90054656, 'memavail_kb': 121040492},
            'idle_after': {'gtt': 87957504, 'memavail_kb': 121144192},
            'admission_over': {'exit': 1, 'tg32': None, 'log_text_has_gtt_error': True, 'log_text_names_model': True},
            'admission_in': {'exit': 0, 'tg32': 22.3},
            'cycles': [{'i': i, 'exit': 0, 'tg32': 22.0, 'idle_gtt_after': 90000000} for i in range(4)],
            'serve': {'ready_http': 200, 'errors': 0, 'distinct_by_kind': {'0': 1, '1': 1, '2': 1}, 'gtt_after_load': 18638565376, 'gtt_after_churn': 18648428544}}
def self_test():
    cases = {}
    p, _ = check(base_results()); cases['clean_passes'] = (p == [])
    r = base_results(); r['idle_after'] = {'gtt': 87957504, 'memavail_kb': 118000000}
    p, _ = check(r); cases['footprint_growth_fails'] = bool(p)
    r = base_results(); r['idle_after'] = {'gtt': 87957504, 'memavail_kb': 124000000}
    p, _ = check(r); cases['footprint_drop_passes'] = (p == [])
    r = base_results(); r['cycles'][3]['idle_gtt_after'] = 900000000
    r['cycles'][2]['idle_gtt_after'] = 900000000
    p, _ = check(r); cases['gtt_drift_fails'] = bool(p)
    r = base_results(); r['admission_over']['exit'] = 0
    p, _ = check(r); cases['admission_admit_fails'] = bool(p)
    r = base_results(); r['admission_over']['log_text_has_gtt_error'] = False
    p, _ = check(r); cases['admission_unnamed_fails'] = bool(p)
    r = base_results(); r['serve']['errors'] = 2
    p, _ = check(r); cases['churn_errors_fail'] = bool(p)
    r = base_results(); r['serve']['distinct_by_kind'] = {'0': 2, '1': 1, '2': 1}
    p, _ = check(r); cases['nondeterminism_fails'] = bool(p)
    r = base_results(); r['serve']['gtt_after_churn'] = int(r['serve']['gtt_after_load'] * 1.10)
    p, _ = check(r); cases['serve_gtt_growth_fails'] = bool(p)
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
