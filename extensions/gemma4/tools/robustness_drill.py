#!/usr/bin/env python3
# F16-160: robustness regression battery drill driver.
#
# Runs the battery-scale Phase 9 legs against a side serve of the
# E4B F16 rung and writes the results file that
# tools/robustness_regression.py grades. Legs (filed slice ->
# battery leg):
#   injection  F16-149 (+149-D1): six corrupt-artifact cases built
#              by GGUF-header patching on reflink copies (the
#              make_cases.py method); each must exit at load with
#              a named error, none may serve.
#   insults    F16-150: disconnect mid-stream, RST kill, floods
#              (sequential + 24-way concurrent), oversized prompt,
#              malformed bodies; health proof after every group.
#              The health proof is the run's own baseline: a greedy
#              64-token completion whose sha256 every later proof
#              must match byte-for-byte (the F16-150/155 oracle
#              discipline, self-baselined so the battery carries
#              no external prompt files).
#   graph      F16-151: GUFO_GRAPH_DECODE=1 serve health must be
#              byte-identical to the eager baseline.
#   spec       F16-152: truncated drafter refused at load; corrupt
#              drafter (byte flips in tensor data) either refused
#              or served with the battery-door output AR-identical
#              (acceptance collapse is the expected degradation).
#   restart    F16-155: 3 kill -9 drills mid-generation; restart +
#              health proof identical to baseline = clean.
#
# Env: GUFO_BIN, ROBUST_OUT, ROBUST_PORT (default 18760),
# GUFO_GEMMA4_MODEL, GUFO_GEMMA4_MTP_MODEL, ROBUST_RESTARTS (3).
# The caller (run_robustness_regression.sh) holds the GPU flock.
# Exit: 0 = results written, 77 = SKIP (inputs missing), 2 = the
# good-model serve itself could not start (no verdict possible).
import hashlib, json, os, shutil, socket, struct, subprocess, sys, threading, time, urllib.request, urllib.error
BIN = os.environ.get('GUFO_BIN', '')
OUT = os.environ.get('ROBUST_OUT', '')
PORT = int(os.environ.get('ROBUST_PORT', '18760'))
MODEL = os.environ.get('GUFO_GEMMA4_MODEL', '')
MTP = os.environ.get('GUFO_GEMMA4_MTP_MODEL', '')
NAME = os.path.basename(MODEL) if MODEL else ''
NRESTART = int(os.environ.get('ROBUST_RESTARTS', '3'))
BOUND = 120.0
SHORT = ('Question: What is the capital of France?\n'
         'Answer: Paris.\n\n'
         'Question: What is the capital of Germany?\n'
         'Answer: Berlin.\n\n'
         'Question: What is the capital of Italy?\n'
         'Answer:')
LOG = None
def log(msg):
    line = f'{time.strftime("%H:%M:%S")} {msg}'
    print(line, flush=True)
    if LOG:
        with open(LOG, 'a', buffering=1) as f: f.write(line + '\n')
def resident_alive():
    try:
        out = subprocess.run(['pgrep', '-f', 'gufo_supervisor.py'], capture_output=True, text=True)
        return bool(out.stdout.strip())
    except Exception:
        return False
def post(body=None, raw=None, timeout=BOUND, path='/v1/completions'):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data=data, headers={'Content-Type': 'application/json'})
    t0 = time.time()
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
        return r.status, r.read(), round(time.time() - t0, 3), None
    except urllib.error.HTTPError as e:
        return e.code, e.read(), round(time.time() - t0, 3), None
    except Exception as e:
        return None, b'', round(time.time() - t0, 3), f'{type(e).__name__}: {e}'
def health():
    body = {'model': NAME, 'prompt': SHORT, 'max_tokens': 64, 'temperature': 0, 'seed': 1234, 'ignore_eos': True, 'cache_prompt': False}
    st, data, wall, err = post(body)
    if st == 200 and data:
        try:
            txt = json.loads(data)['choices'][0].get('text', '')
            return hashlib.sha256(txt.encode()).hexdigest(), wall
        except Exception as e:
            return None, wall
    return None, wall
class Serve:
    def __init__(self, tag, model, extra=(), env_extra=None, name=None):
        self.tag = tag; self.log_path = os.path.join(OUT, f'serve_{tag}.log')
        env = dict(os.environ); env['GUFO_KV_CACHE_TYPE'] = 'f16'
        if env_extra: env.update(env_extra)
        args = [BIN, 'serve', 'llm', '--host', '127.0.0.1', '--port', str(PORT), '--model', model, '--served-model-name', name or os.path.basename(model), '--context', '32768', '--cache-ram-bytes', 'off'] + list(extra)
        self.f = open(self.log_path, 'wb')
        self.p = subprocess.Popen(args, stdout=self.f, stderr=subprocess.STDOUT, env=env)
        log(f'serve {tag} pid={self.p.pid}')
    def wait_ready(self, timeout=300):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.p.poll() is not None: return False
            try:
                q = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/models')
                if urllib.request.urlopen(q, timeout=5).status == 200: return True
            except Exception: pass
            time.sleep(2)
        return False
    def log_text(self):
        try:
            with open(self.log_path, 'rb') as f: return f.read().decode('utf-8', 'replace')
        except Exception: return ''
    def stop(self, kill=False):
        try:
            self.p.kill() if kill else self.p.terminate()
            self.p.wait(timeout=30)
        except Exception:
            try: self.p.kill()
            except Exception: pass
        self.f.close(); time.sleep(2)
# ---- GGUF case building (F16-149 make_cases.py method) ----
def parse_gguf(d):
    o = 4; ver, nt, nkv = struct.unpack_from('<IQQ', d, o); o += 20
    def rdstr(o):
        n = struct.unpack_from('<Q', d, o)[0]; return d[o+8:o+8+n].decode(), o + 8 + n
    TSZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    kv = {}
    for i in range(nkv):
        k, o2 = rdstr(o); t = struct.unpack_from('<I', d, o2)[0]; o2 += 4; vs = o2
        if t == 8: v, o2 = rdstr(o2)
        elif t == 9:
            et = struct.unpack_from('<I', d, o2)[0]; o2 += 4; n = struct.unpack_from('<Q', d, o2)[0]; o2 += 8
            if et == 8:
                for _ in range(n): _, o2 = rdstr(o2)
            else: o2 += TSZ[et] * n
        else: o2 += TSZ.get(t, 4)
        kv[k] = (t, vs); o = o2
    tensors = {}
    for i in range(nt):
        ns = o; nm, o2 = rdstr(o); nd = struct.unpack_from('<I', d, o2)[0]; o2 += 4
        dims_off = o2; dims = struct.unpack_from('<' + 'Q' * nd, d, o2); o2 += 8 * nd
        type_off = o2; typ, off = struct.unpack_from('<IQ', d, o2); o2 += 12
        tensors[nm] = {'name_off': ns + 8, 'dims_off': dims_off, 'dims': dims, 'type_off': type_off, 'type': typ}
        o = o2
    return kv, tensors
def build_case(case, dst):
    if os.path.exists(dst): os.remove(dst)
    if case == 'trunc':
        with open(MODEL, 'rb') as f, open(dst, 'wb') as g: g.write(f.read(1073741824))
        return
    r = subprocess.run(['cp', '--reflink=always', MODEL, dst])
    if r.returncode != 0: shutil.copyfile(MODEL, dst)
    with open(dst, 'r+b') as f:
        hdr = f.read(16000000); kv, tn = parse_gguf(hdr)
        if case == 'type':
            t = tn['token_embd.weight']; assert t['type'] == 1, t
            f.seek(t['type_off']); f.write(struct.pack('<I', 8))
        elif case == 'ple':
            t = tn['per_layer_token_embd.weight']
            f.seek(t['name_off']); f.write(b'x')
        elif case == 'census':
            t, vs = kv['gemma4.block_count']; assert t == 4
            f.seek(vs); f.write(struct.pack('<I', 9999))
        elif case == 'scalar_dim0':
            t = tn['rope_freqs.weight']; assert t['dims'] == (256,), t
            f.seek(t['dims_off']); f.write(struct.pack('<Q', 0))
        elif case == 'scalar_nan':
            t, vs = kv['gemma4.rope.freq_base']; assert t == 6
            f.seek(vs); f.write(struct.pack('<I', 0x7fc00000))
        else: raise SystemExit('unknown case ' + case)
def main():
    global LOG
    if not BIN or not OUT or not MODEL or not os.path.isfile(MODEL) or not os.path.isfile(BIN):
        print('SKIP: GUFO_BIN / ROBUST_OUT / GUFO_GEMMA4_MODEL missing'); return 77
    os.makedirs(os.path.join(OUT, 'cases'), exist_ok=True)
    LOG = os.path.join(OUT, 'drill.log')
    res = {'resident_before': resident_alive(), 'injection': {}, 'insults': {'health_after': {}, 'hangs': 0, 'serve_died': False, 'flood_conn_drops': 0}, 'graph': {}, 'spec': {}, 'restart_n': NRESTART, 'restart_drills': []}
    hangs = [0]
    def tracked_post(**kw):
        st, data, wall, err = post(**kw)
        if wall > BOUND: hangs[0] += 1
        return st, data, wall, err
    # ---- injection legs ----
    for case in ['trunc', 'type', 'ple', 'census', 'scalar_dim0', 'scalar_nan']:
        dst = os.path.join(OUT, 'cases', case + '.gguf')
        build_case(case, dst)
        s = Serve('inj_' + case, dst)
        ready = s.wait_ready(timeout=240)
        served = False
        if ready:
            st, data, wall, err = tracked_post(body={'model': case + '.gguf', 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 1, 'temperature': 0}, path='/v1/chat/completions')
            served = (st == 200)
        rc = s.p.poll()
        s.stop(kill=True)
        txt = s.log_text()
        named = ('Error loading model' in txt) or ('load_failed' in txt) or ('error' in txt.lower() and rc not in (None, 0))
        res['injection'][case] = {'served': served, 'rejected': (rc is not None and not served), 'error_named': bool(named), 'exit': rc}
        log(f'injection {case}: served={served} exit={rc} named={named}')
        os.remove(dst)
    # ---- good serve: insults ----
    s = Serve('main', MODEL)
    if not s.wait_ready(timeout=600):
        log('MAIN SERVE FAILED TO START'); s.stop(kill=True); return 2
    base, wall = health()
    if not base:
        log('BASELINE HEALTH FAILED'); s.stop(kill=True); return 2
    res['insults']['baseline_hash'] = base
    log(f'baseline health sha256={base}')
    def health_ok(tag):
        h, w = health(); ok = (h == base)
        res['insults']['health_after'][tag] = ok
        log(f'health after {tag}: ok={ok}')
        return ok
    def raw_stream(rst=False):
        body = {'model': NAME, 'prompt': SHORT, 'max_tokens': 1024, 'temperature': 0, 'seed': 1234, 'ignore_eos': True, 'stream': True}
        b = json.dumps(body).encode()
        req = (b'POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: ' + str(len(b)).encode() + b'\r\nConnection: close\r\n\r\n' + b)
        sk = socket.create_connection(('127.0.0.1', PORT), timeout=10); sk.settimeout(15)
        sk.sendall(req); got = b''
        try:
            while len(got) < 4096:
                d = sk.recv(4096)
                if not d: break
                got += d
                if len(got) > 200: break
        except Exception: pass
        if rst: sk.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
        sk.close(); return len(got)
    raw_stream(); time.sleep(2); health_ok('disconnect')
    raw_stream(rst=True); time.sleep(2); health_ok('rst')
    codes = {}
    for i in range(12):
        st, data, w, err = tracked_post(body={'model': NAME, 'prompt': SHORT, 'max_tokens': 8, 'temperature': 0, 'seed': 1234})
        codes[str(st)] = codes.get(str(st), 0) + 1
    log(f'flood sequential codes={codes}'); health_ok('flood_sequential')
    results24 = [None] * 24
    def worker(i):
        results24[i] = post(body={'model': NAME, 'prompt': SHORT, 'max_tokens': 8, 'temperature': 0, 'seed': 1234})
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(24)]
    for t in ths: t.start()
    for t in ths: t.join(timeout=BOUND + 30)
    drops = sum(1 for r in results24 if r and r[0] is None)
    codes24 = {}
    for r in results24:
        if r: codes24[str(r[0])] = codes24.get(str(r[0]), 0) + 1
    res['insults']['flood_conn_drops'] = drops
    log(f'flood concurrent codes={codes24} conn_drops={drops}'); health_ok('flood_concurrent')
    big = 'The capital of France is Paris. The Rhine flows into the North Sea. ' * 20000
    st, data, w, err = tracked_post(body={'model': NAME, 'prompt': big, 'max_tokens': 8, 'temperature': 0})
    log(f'oversized prompt status={st} wall={w}'); health_ok('oversized')
    for nm, raw in [('not_json', b'not json'), ('empty_body', b''), ('garbage_bytes', bytes(range(256)) * 4), ('unknown_model', json.dumps({'prompt': 'hi', 'model': 'nope'}).encode()), ('max_tokens_negative', json.dumps({'prompt': 'hi', 'max_tokens': -1}).encode())]:
        st, data, w, err = tracked_post(raw=raw, timeout=60)
        log(f'malformed {nm} status={st}')
    health_ok('malformed')
    res['insults']['hangs'] = hangs[0]
    res['insults']['serve_died'] = (s.p.poll() is not None)
    s.stop()
    # ---- graph leg ----
    s = Serve('graph', MODEL, env_extra={'GUFO_GRAPH_DECODE': '1'})
    if s.wait_ready(timeout=600):
        h, w = health(); res['graph'] = {'hash_equal': (h == base), 'hash': h}
        log(f'graph health sha256={h} equal={h == base}')
    else:
        res['graph'] = {'hash_equal': False, 'hash': None}; log('graph serve failed to start')
    s.stop(kill=True)
    # ---- spec legs ----
    if MTP and os.path.isfile(MTP):
        trunc = os.path.join(OUT, 'cases', 'drafter_trunc.gguf')
        with open(MTP, 'rb') as f, open(trunc, 'wb') as g: g.write(f.read(1048576))
        s = Serve('spec_trunc', MODEL, extra=('--speculative', 'mtp', '--mtp-model', trunc))
        ready = s.wait_ready(timeout=240); rc = s.p.poll(); s.stop(kill=True)
        res['spec']['trunc_drafter'] = {'served': ready, 'refused': not ready}
        log(f'spec trunc drafter: ready={ready} exit={rc}')
        os.remove(trunc)
        corrupt = os.path.join(OUT, 'cases', 'drafter_corrupt.gguf')
        r = subprocess.run(['cp', '--reflink=always', MTP, corrupt])
        if r.returncode != 0: shutil.copyfile(MTP, corrupt)
        size = os.path.getsize(corrupt)
        with open(corrupt, 'r+b') as f:
            for frac in (0.35, 0.5, 0.65, 0.8):
                f.seek(int(size * frac)); f.write(bytes([0xFF] * 4096))
        s = Serve('spec_corrupt', MODEL, extra=('--speculative', 'mtp', '--mtp-model', corrupt))
        ready = s.wait_ready(timeout=300)
        if ready:
            h, w = health()
            res['spec']['corrupt_drafter'] = {'served': True, 'refused': False, 'ar_identical': (h == base), 'hash': h}
            log(f'spec corrupt drafter: served, health sha256={h} ar_identical={h == base}')
        else:
            res['spec']['corrupt_drafter'] = {'served': False, 'refused': True, 'ar_identical': False}
            log('spec corrupt drafter: refused at load')
        s.stop(kill=True); os.remove(corrupt)
    else:
        log('SKIP spec legs: GUFO_GEMMA4_MTP_MODEL missing')
        res['spec'] = {'trunc_drafter': {'served': False, 'refused': True}, 'corrupt_drafter': {'served': False, 'refused': True, 'ar_identical': False}, 'skipped': True}
    # ---- restart drills ----
    s = Serve('restart0', MODEL)
    if not s.wait_ready(timeout=600):
        log('RESTART SERVE FAILED'); s.stop(kill=True); return 2
    for i in range(NRESTART):
        out = {'chunks': 0, 'done': False}
        def gen(out=out):
            body = {'model': NAME, 'prompt': SHORT, 'max_tokens': 1024, 'temperature': 0, 'seed': 1234, 'ignore_eos': True, 'stream': True, 'cache_prompt': False}
            req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            try:
                r = urllib.request.urlopen(req, timeout=300)
                while True:
                    chunk = r.readline()
                    if not chunk: break
                    out['chunks'] += 1
                out['done'] = True
            except Exception: pass
        th = threading.Thread(target=gen, daemon=True); th.start()
        time.sleep(8)
        in_flight = th.is_alive() and not out['done']
        s.stop(kill=True)
        th.join(timeout=15)
        s = Serve(f'restart{i+1}', MODEL)
        rok = s.wait_ready(timeout=600)
        h, w = health() if rok else (None, 0)
        clean = bool(rok and in_flight and h == base)
        res['restart_drills'].append({'i': i, 'clean': clean, 'in_flight': in_flight, 'health_ok': (h == base)})
        log(f'restart drill {i}: clean={clean} in_flight={in_flight} health_ok={h == base}')
        if not rok: break
    s.stop(kill=True)
    res['resident_after'] = resident_alive()
    with open(os.path.join(OUT, 'results.json'), 'w') as f: json.dump(res, f, indent=1)
    log('ROBUSTNESS_DRILL_DONE')
    return 0
if __name__ == '__main__':
    sys.exit(main())
