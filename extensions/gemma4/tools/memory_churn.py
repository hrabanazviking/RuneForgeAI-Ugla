#!/usr/bin/env python3
# F16-127: memory regression battery driver (measurement only).
# Performs, in order:
#   1. idle footprint baseline (GTT used + MemAvailable, averaged)
#   2. ADMISSION legs (F16-117): an over-budget load attempt under
#      GUFO_GTT_BUDGET_BYTES=1000000000 must be refused, and an
#      in-budget load of the same fixture must be admitted.
#   3. CHURN legs (F16-125, battery scale): MEM_CYCLES fresh-process
#      load/unload bench cycles round-robin over the five supported
#      E4B ladder rungs, then one side serve answering MEM_REQUESTS
#      mixed greedy requests (deterministic, zero errors expected).
#   4. idle footprint after churn (same averaging as the baseline).
# Raw measurements land in results.json; the gates live in
# memory_regression.py. Env: GUFO_BIN, MEM_OUT, MEM_CYCLES (10),
# MEM_REQUESTS (12), MEM_PORT (18747), RESIDENT_PID (env override;
# default: the live gufo-resident supervisor MainPID via systemctl,
# falling back to a gufo_supervisor.py process scan -- never a
# hardcoded pid, which goes stale at every redeploy, REG-019).
import json, os, re, subprocess, time, urllib.request
BIN = os.environ['GUFO_BIN']
OUT = os.environ.get('MEM_OUT', os.path.expanduser('~/src/gufo-f16-bench/membatt127'))
LAD = os.environ.get('GUFO_GEMMA4_LADDER', '/mnt/vault/finetune-master/gguf-ladder')
RUNGS = ['F16', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M']
CYCLES = int(os.environ.get('MEM_CYCLES', '10'))
NREQ = int(os.environ.get('MEM_REQUESTS', '12'))
PORT = int(os.environ.get('MEM_PORT', '18747'))
def resolve_resident_pid():
    env = os.environ.get('RESIDENT_PID', '').strip()
    if env:
        return env
    try:
        out = subprocess.run(['systemctl', 'show', 'gufo-resident.service', '-p', 'MainPID', '--value'], capture_output=True, text=True, timeout=10)
        pid = out.stdout.strip()
        if pid and pid != '0':
            return pid
    except Exception:
        pass
    try:
        out = subprocess.run(['pgrep', '-f', 'gufo_supervisor.py'], capture_output=True, text=True, timeout=10)
        lines = [l.strip() for l in out.stdout.splitlines() if l.strip()]
        if lines:
            return lines[0]
    except Exception:
        pass
    return ''
RPID = resolve_resident_pid()
os.makedirs(OUT + '/cycles', exist_ok=True)
def path(r): return f'{LAD}/gemma4-e4b-heretic-housetuned.{r}.gguf'
def gtt():
    try: return int(open('/sys/class/drm/card1/device/mem_info_gtt_used').read())
    except Exception: return -1
def memavail_kb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable'): return int(line.split()[1])
    return -1
def memtotal_kb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemTotal'): return int(line.split()[1])
    return -1
def resident_alive():
    if not RPID:
        return False
    return subprocess.run(['kill', '-0', RPID], capture_output=True).returncode == 0
def idle_sample(n=3, dt=1.0):
    gs, ms = [], []
    for _ in range(n):
        gs.append(gtt()); ms.append(memavail_kb()); time.sleep(dt)
    return {'gtt': sum(gs) // len(gs), 'memavail_kb': sum(ms) // len(ms)}
def bench(model, logname, extra_env=None):
    env = dict(os.environ); env.update(extra_env or {})
    with open(f'{OUT}/{logname}', 'w') as f:
        p = subprocess.run([BIN, 'bench', '-m', model, '-p', '128', '-n', '32', '-r', '1'], stdout=f, stderr=subprocess.STDOUT, timeout=900, env=env)
    txt = open(f'{OUT}/{logname}').read()
    tg = re.search(r'tg32 \|\s+([0-9.]+)', txt)
    return {'exit': p.returncode, 'tg32': float(tg.group(1)) if tg else None, 'log': logname}
res = {'memtotal_kb': memtotal_kb(), 'cycles_n': CYCLES, 'requests_n': NREQ, 'rungs': RUNGS}
res['resident_before'] = resident_alive()
res['idle_before'] = idle_sample()
# Admission legs.
res['admission_over'] = bench(path('F16'), 'admission_over.log', {'GUFO_GTT_BUDGET_BYTES': '1000000000'})
res['admission_over']['log_text_has_gtt_error'] = 'GTT budget exceeded' in open(f"{OUT}/admission_over.log").read()
res['admission_over']['log_text_names_model'] = 'gemma4-e4b-heretic-housetuned.F16.gguf' in open(f"{OUT}/admission_over.log").read()
res['admission_in'] = bench(path('F16'), 'admission_in.log')
# Process churn.
cycles = []
for i in range(CYCLES):
    r = RUNGS[i % len(RUNGS)]
    c = bench(path(r), f'cycles/c{i:02d}_{r}.log')
    c.update({'i': i, 'rung': r, 'idle_gtt_after': gtt(), 'idle_memavail_kb_after': memavail_kb()})
    cycles.append(c)
    print(f'cycle {i+1}/{CYCLES} {r} exit={c["exit"]}', flush=True)
res['cycles'] = cycles
# Serve churn (mixed greedy requests, deterministic).
serve_log = open(f'{OUT}/serve.log', 'w')
sp = subprocess.Popen([BIN, 'serve', 'llm', '-m', path('F16'), '-i', '127.0.0.1', '-p', str(PORT), '-j', '2', '-c', '32768', '-t', '0', '-s', '42', '--think', 'off', '--speculative', 'off', '--cache-ram-bytes', 'off', '--max-pending', '4'], stdout=serve_log, stderr=subprocess.STDOUT)
leg = {'serve_pid': sp.pid, 'ready_http': 0}
for _ in range(90):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models', timeout=5) as r: leg['ready_http'] = r.status
    except Exception: leg['ready_http'] = 0
    if leg['ready_http'] == 200 or sp.poll() is not None: break
    time.sleep(2)
if leg['ready_http'] == 200:
    time.sleep(2)
    leg['gtt_after_load'] = gtt()
    mid = json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models', timeout=60))['data'][0]['id']
    LONG = 'The quick brown fox jumps over the lazy dog near the river bank while the wind moves through the pine trees. '
    def chat(content, mt):
        body = {'model': mid, 'messages': [{'role': 'user', 'content': content}], 'temperature': 0, 'seed': 42, 'max_tokens': mt}
        req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        try:
            r = json.load(urllib.request.urlopen(req, timeout=1200))
            return r['choices'][0]['message']['content']
        except Exception as e:
            return f'ERR {e!r}'
    outs = {}
    for i in range(NREQ):
        k = i % 3
        if k == 0: outs[i] = chat('Explain why the sky is blue, in two short paragraphs.', 96)
        elif k == 1: outs[i] = chat(LONG * 40 + ' In one sentence, what animal jumps over the dog?', 64)
        else: outs[i] = chat('List the first five prime numbers, separated by commas.', 32)
    leg['errors'] = sum(1 for v in outs.values() if v.startswith('ERR'))
    leg['distinct_by_kind'] = {str(k): len(set(outs[i] for i in outs if i % 3 == k)) for k in range(3)}
    leg['gtt_after_churn'] = gtt()
sp.terminate()
try: sp.wait(timeout=30)
except Exception: sp.kill(); sp.wait()
leg['serve_exit'] = sp.returncode
res['serve'] = leg
time.sleep(10)
res['idle_after'] = idle_sample()
res['resident_after'] = resident_alive()
json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1)
print('MEMORY_CHURN_DONE')
