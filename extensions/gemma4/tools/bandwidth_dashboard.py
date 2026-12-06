#!/usr/bin/env python3
# F16-063: achieved-bandwidth dashboard.
#
# Turns a rocprofv3 kernel-trace CSV (from the standard `gufo bench`
# fixture run) into a permanent roofline report: for every kernel,
# time share; for every byte-attributed consumer, achieved GB/s and
# % of the F16-001 pure-READ roofline (242.2 GB/s).
#
# Byte attribution is shape-derived, never guessed: HalfGemv decode
# consumers of the Gemma4 E4B F16 rung (K=2560, F16 weights) are
# attributed exactly as the F16-047 GEMV map proved them (grid X in
# workgroups -> output rows; bytes = rows * 2560 * 2). Kernels whose
# traffic is not a pure function of dispatch shape (attention KV
# scans depend on live depth and layout) are listed with time share
# only and marked n/a -- the dashboard never fabricates a GB/s.
#
# Usage:
#   bandwidth_dashboard.py LABEL=trace.csv [LABEL=trace.csv ...]
#                          [--roofline 242.2] [--tokens N] [--json OUT]
#                          [--serve-log serve.log]
# F16-111: --serve-log aggregates the serve log's per-step
# ACCEPTANCE lines (per-request draft/accept counters by request
# class/backend, emitted by the gemma4 serve runner) into an
# acceptance section beside the bandwidth tables.
# With no --tokens, the decode segment is isolated exactly as in
# F16-047: the last N single-row forwards, delimited by PleGather
# dispatches with Grid_Size_X == 256 (one per decode forward).
import csv, json, re, sys
from collections import defaultdict

ROOF = 242.2  # GB/s pure READ, F16-001 (gfx1151, this machine)
QKV_GRIDS = {2048, 3072, 4096, 6144}
GLOBAL = {5, 11, 17, 23, 29, 35, 41}  # layers with attn_q N=4096
K_DIM = 2560  # E4B hidden size; F16 weights = 2 bytes/elem

def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get('Kind') != 'KERNEL_DISPATCH':
                continue
            rows.append((int(r['Dispatch_Id']),
                         int(r['End_Timestamp']) - int(r['Start_Timestamp']),
                         r['Kernel_Name'], int(r['Grid_Size_X']),
                         int(r['Grid_Size_Y']),
                         int(r['Workgroup_Size_X'])))
    rows.sort()
    return rows

def short(n):
    n = n.replace('(anonymous namespace)::', '').removeprefix('void ')
    return n.split('(')[0].split('::')[-1]

def segment(rows, tokens):
    g1 = [i for i, r in enumerate(rows)
          if 'PleGather' in r[2] and r[3] == 256]
    if tokens is None and len(g1) >= 50:
        # F16-047 semantics: one GridX==256 PleGather per decode
        # forward; the segment is every dispatch from the first one.
        return rows[g1[0]:], len(g1)
    if tokens is not None and len(g1) > tokens:
        return rows[g1[-tokens - 1]:], tokens
    return rows, tokens

def analyze(path, label, roof, tokens_arg):
    rows = load(path)
    seg, ntok = segment(rows, tokens_arg)
    if not ntok:
        print(f'== {label}: cannot isolate decode segment in {path}')
        return None
    tot = sum(d for _, d, _, _, _, _ in seg)
    print(f'== {label} DECODE segment dispatches={len(seg)} tokens={ntok} '
          f'total_kernel_ms={tot/1e6:.1f} ms/token={tot/ntok/1e6:.3f}')
    byk = defaultdict(lambda: [0, 0])
    for _, dur, n, gx, gy, w in seg:
        byk[short(n)][0] += dur; byk[short(n)][1] += 1
    print(f'   {"kernel":44s} {"ms":>9s} {"share":>6s} {"count":>7s} {"avg_us":>9s}  GB/s  %roof')
    for n, (d, c) in sorted(byk.items(), key=lambda kv: -kv[1][0]):
        print(f'   {n[:44]:44s} {d/1e6:9.2f} {100*d/tot:5.2f}% {c:7d} {d/c/1000:9.2f}  n/a (not shape-attributed)')
    # Consumer attribution. Two dispatch dialects exist in the
    # campaign traces: the F16-047-era dialect (every projection a
    # HalfGemv, consumers told apart by dispatch sequence) and the
    # current dialect (F16-048/050/051/055 fusions split the GEMV
    # traffic across dedicated kernels, each shape-derived from its
    # grid; the HalfGemv remainder is told apart by grid alone --
    # verified against the segment histogram at f860b8c1, where the
    # attributed total reproduces the F16-047 9.288 GB/token).
    cons = defaultdict(lambda: [0, 0, 0])
    anomalies = defaultdict(int)
    names = {short(n) for _, _, n, _, _, _ in seg}
    fused = any('FusedSwiGlu' in n or 'FusedQkv' in n or 'Epilogue' in n for n in names)
    if fused:
        epi_i = 0
        for _, dur, n, gx, gy, w in seg:
            sn = short(n); g = gx // w if w else gx
            if 'FusedSwiGlu' in sn:
                cons['ffn_gate_up'][0] += dur; cons['ffn_gate_up'][1] += 1; cons['ffn_gate_up'][2] += g * 2 * K_DIM * 2
            elif 'AttnOutputEpilogue' in sn:
                li = epi_i % 42; epi_i += 1
                k = 4096 if li in GLOBAL else 2048
                cons['attn_output'][0] += dur; cons['attn_output'][1] += 1; cons['attn_output'][2] += g * k * 2
            elif 'FusedQkv' in sn:
                hd = 512 if '<512>' in sn else 256
                cons['fused_qkv'][0] += dur; cons['fused_qkv'][1] += 1; cons['fused_qkv'][2] += g * hd * K_DIM * 2
            elif 'HalfGemvShortK' in sn:
                cons['ple_proj'][0] += dur; cons['ple_proj'][1] += 1; cons['ple_proj'][2] += g * 8 * 256 * 2
            elif 'HalfGemv' in sn:
                if g == 262144:
                    cons['lm_head'][0] += dur; cons['lm_head'][1] += 1; cons['lm_head'][2] += 262144 * K_DIM * 2
                elif g == 10752:
                    cons['ple_model_proj'][0] += dur; cons['ple_model_proj'][1] += 1; cons['ple_model_proj'][2] += 10752 * K_DIM * 2
                elif g == 2560:
                    cons['ffn_down'][0] += dur; cons['ffn_down'][1] += 1; cons['ffn_down'][2] += 2560 * 10240 * 2
                elif g == 256:
                    cons['ple_inp_gate'][0] += dur; cons['ple_inp_gate'][1] += 1; cons['ple_inp_gate'][2] += 256 * K_DIM * 2
                elif g in (2048, 4096):
                    cons['attn_q'][0] += dur; cons['attn_q'][1] += 1; cons['attn_q'][2] += g * K_DIM * 2
                else:
                    anomalies[f'grid_{g}'] += 1
                    cons[f'other_halfgemv_{g}'][0] += dur; cons[f'other_halfgemv_{g}'][1] += 1
    else:
        layer = -1; stage2560 = 0
        for _, dur, n, gx, gy, w in seg:
            if 'HalfGemv' not in n: continue
            g = gx // w if w else gx
            if g in QKV_GRIDS:
                layer += 1; stage2560 = 0
                cons['fused_qkv'][0] += dur; cons['fused_qkv'][1] += 1; cons['fused_qkv'][2] += g * K_DIM * 2
            elif g == 20480:
                cons['ffn_gate_up'][0] += dur; cons['ffn_gate_up'][1] += 1; cons['ffn_gate_up'][2] += 20480 * K_DIM * 2
            elif g == 256:
                cons['ple_inp_gate'][0] += dur; cons['ple_inp_gate'][1] += 1; cons['ple_inp_gate'][2] += 256 * K_DIM * 2
            elif g == 10752:
                cons['ple_model_proj'][0] += dur; cons['ple_model_proj'][1] += 1; cons['ple_model_proj'][2] += 10752 * K_DIM * 2
            elif g == 262144:
                cons['lm_head'][0] += dur; cons['lm_head'][1] += 1; cons['lm_head'][2] += 262144 * K_DIM * 2
            elif g == 2560:
                stage2560 += 1
                li = layer % 42
                if stage2560 == 1:
                    k = 4096 if li in GLOBAL else 2048
                    cons['attn_output'][0] += dur; cons['attn_output'][1] += 1; cons['attn_output'][2] += K_DIM * k * 2
                elif stage2560 == 2:
                    cons['ffn_down'][0] += dur; cons['ffn_down'][1] += 1; cons['ffn_down'][2] += K_DIM * 10240 * 2
                elif stage2560 == 3:
                    cons['ple_proj'][0] += dur; cons['ple_proj'][1] += 1; cons['ple_proj'][2] += K_DIM * 256 * 2
                else:
                    anomalies['extra_2560'] += 1
                    cons['unclassified_2560'][0] += dur; cons['unclassified_2560'][1] += 1
            else:
                anomalies[f'grid_{g}'] += 1
                cons[f'other_halfgemv_{g}'][0] += dur; cons[f'other_halfgemv_{g}'][1] += 1
    out = {'label': label, 'tokens': ntok, 'total_kernel_ms': tot / 1e6,
           'ms_per_token': tot / ntok / 1e6, 'consumers': {}, 'anomalies': dict(anomalies)}
    print(f'   -- byte-attributed consumers (bytes = shape-derived weight reads) --')
    for name, (d, c, b) in sorted(cons.items(), key=lambda kv: -kv[1][0]):
        gbs = b / (d / 1e9) / 1e9 if d else 0.0
        print(f'   G {name:16s} {d/1e6:9.2f} ms {100*d/tot:5.2f}% x{c:<6} avg={d/c/1000:8.2f} us bytes/tok={b/ntok/1e6:8.2f} MB GB/s={gbs:7.2f} roof={100*gbs/roof:5.1f}%')
        out['consumers'][name] = {'ms': d / 1e6, 'share_pct': 100 * d / tot, 'count': c,
                                   'avg_us': d / c / 1000, 'bytes_per_token': b / ntok,
                                   'GBs': gbs, 'roof_pct': 100 * gbs / roof}
    gt = sum(v[0] for v in cons.values()); gb = sum(v[2] for v in cons.values())
    if gt:
        blended = gb / (gt / 1e9) / 1e9
        eff = gb / (tot / 1e9) / 1e9
        print(f'   G TOTAL attributed {gt/1e6:.2f} ms {100*gt/tot:.2f}% blended GB/s={blended:.2f} roof={100*blended/roof:.1f}%')
        print(f'   G WHOLE-DECODE effective (attributed bytes / all kernel time) GB/s={eff:.2f} roof={100*eff/roof:.1f}% bytes/token={gb/ntok/1e9:.3f} GB')
        out['blended_GBs'] = blended; out['blended_roof_pct'] = 100 * blended / roof
        out['effective_GBs'] = eff; out['effective_roof_pct'] = 100 * eff / roof
        out['attributed_bytes_per_token'] = gb / ntok
    if fused:
        print(f'   dialect=fused (F16-048/050/051/055 kernels present); anomalies: {dict(anomalies)}')
    else:
        print(f'   dialect=legacy; layers counted (qkv dispatches) = {cons["fused_qkv"][1]} (expect 42*ntok = {42*ntok}); anomalies: {dict(anomalies)}')
    return out

ACCEPTANCE_RE = re.compile(
    r'ACCEPTANCE class=(\S+) requests=(\d+) engaged=(\d+) '
    r'drafted=(\d+) accepted=(\d+) rate=([0-9.]+)')

def acceptance(path):
    agg = {}
    with open(path) as f:
        for line in f:
            m = ACCEPTANCE_RE.search(line)
            if not m: continue
            c = agg.setdefault(m.group(1), [0, 0, 0, 0])
            c[0] += int(m.group(2)); c[1] += int(m.group(3))
            c[2] += int(m.group(4)); c[3] += int(m.group(5))
    print(f'== ACCEPTANCE TELEMETRY (F16-111) serve log = {path}')
    if not agg:
        print('   no ACCEPTANCE lines in this log')
        return {}
    print(f'   {"class":10s} {"requests":>9s} {"engaged":>8s} {"drafted":>8s} {"accepted":>9s} {"rate":>7s}')
    out = {}
    for name in sorted(agg):
        r, e, d, a = agg[name]
        rate = a / d if d else 0.0
        print(f'   {name:10s} {r:9d} {e:8d} {d:8d} {a:9d} {rate:7.4f}')
        out[name] = {'requests': r, 'engaged': e, 'drafted': d,
                     'accepted': a, 'rate': rate}
    return out

def main():
    args = sys.argv[1:]
    roof = ROOF; tokens = None; json_out = None; specs = []; serve_logs = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == '--roofline': roof = float(args[i + 1]); i += 2
        elif a == '--tokens': tokens = int(args[i + 1]); i += 2
        elif a == '--json': json_out = args[i + 1]; i += 2
        elif a == '--serve-log': serve_logs.append(args[i + 1]); i += 2
        else: specs.append(a); i += 1
    print(f'ACHIEVED-BANDWIDTH DASHBOARD  roofline = {roof:.1f} GB/s pure READ (F16-001)')
    results = {}
    for s in specs:
        label, path = s.split('=', 1)
        r = analyze(path, label, roof, tokens)
        if r: results[label] = r
    for path in serve_logs:
        acc = acceptance(path)
        if acc: results.setdefault('acceptance', {}).update(acc)
    if json_out:
        with open(json_out, 'w') as f: json.dump(results, f, indent=1)
    return 0

if __name__ == '__main__':
    sys.exit(main())
