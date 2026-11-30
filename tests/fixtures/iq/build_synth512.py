# synth512 builder (T2 IQ fixture corpus): synthetic 2-layer llama GGUF,
# embedding 512, ffn 1024, heads 8, vocab 512, stories tokenizer copied from
# the pinned stories260K.F16.gguf, seeded random weights (numpy seed 42).
# All rows 512/1024 wide (divisible by 256) so llama-quantize places genuine
# IQ tensors. Requires GUFO_FIXTURE_MODELS to point at the models dir holding
# the pinned stories260K.F16.gguf. See FIXTURES.md.
import struct, sys
import numpy as np
sys.path.insert(0,'/tmp')
from gguf_tools import parse

import os
MODELS = os.environ.get('GUFO_FIXTURE_MODELS', os.path.expanduser('~/src/gufo-fixtures-models'))
src = parse(os.path.join(MODELS, 'stories260K.F16.gguf'))
tok_kvs = {k:v for k,v in src['kvs'].items() if k.startswith('tokenizer.')}
print('tokenizer kvs copied:', sorted(tok_kvs.keys()))

rng = np.random.default_rng(42)
EMB, FFN, LAYERS = 512, 1024, 2
def mat(rows_in, rows_out):
    return (rng.standard_normal((rows_out, rows_in), dtype=np.float32) * np.float32(0.5/np.sqrt(rows_in))).astype(np.float32)
def vec(n, fill=None):
    if fill is not None: return np.full((n,), fill, dtype=np.float32)
    return (rng.standard_normal((n,), dtype=np.float32)*np.float32(0.02)).astype(np.float32)

tensors = []  # (name, dims, ndarray shaped reversed-dims)
def add(name, dims, arr): tensors.append((name, dims, arr))
add('token_embd.weight', [EMB,512], mat(EMB,512))
for i in range(LAYERS):
    p=f'blk.{i}.'
    add(p+'attn_norm.weight', [EMB], vec(EMB,1.0))
    add(p+'attn_q.weight', [EMB,EMB], mat(EMB,EMB))
    add(p+'attn_k.weight', [EMB,EMB], mat(EMB,EMB))
    add(p+'attn_v.weight', [EMB,EMB], mat(EMB,EMB))
    add(p+'attn_output.weight', [EMB,EMB], mat(EMB,EMB))
    add(p+'ffn_norm.weight', [EMB], vec(EMB,1.0))
    add(p+'ffn_gate.weight', [EMB,FFN], mat(EMB,FFN))
    add(p+'ffn_down.weight', [FFN,EMB], mat(FFN,EMB))
    add(p+'ffn_up.weight', [EMB,FFN], mat(EMB,FFN))
add('output_norm.weight', [EMB], vec(EMB,1.0))
add('output.weight', [EMB,512], mat(EMB,512))
print('tensors:', len(tensors))

kvs = []  # (key, typeid, value) typeid: 4=u32, 6=f32, 8=str, 9=array(elemtype, list)
kvs.append(('general.architecture',8,'llama'))
kvs.append(('general.name',8,'synth512'))
kvs.append(('general.quantization_version',4,2))
kvs.append(('llama.context_length',4,512))
kvs.append(('llama.embedding_length',4,EMB))
kvs.append(('llama.block_count',4,LAYERS))
kvs.append(('llama.feed_forward_length',4,FFN))
kvs.append(('llama.attention.head_count',4,8))
kvs.append(('llama.attention.head_count_kv',4,8))
kvs.append(('llama.attention.layer_norm_rms_epsilon',6,1e-5))
kvs.append(('llama.rope.freq_base',6,10000.0))
for k,v in tok_kvs.items():
    if isinstance(v, list):
        if v and isinstance(v[0], str): et=8
        elif k.endswith('token_type'): et=5
        else: et=6
        kvs.append((k,9,(et,v)))
    elif isinstance(v, str): kvs.append((k,8,v))
    elif isinstance(v, bool): kvs.append((k,7,v))
    elif isinstance(v, int): kvs.append((k,4,v))
    elif isinstance(v, float): kvs.append((k,6,v))

def enc_str(s):
    b=s.encode('utf-8'); return struct.pack('<Q',len(b))+b
def enc_val(t, v):
    if t==8: return enc_str(v)
    if t==4: return struct.pack('<I',v)
    if t==5: return struct.pack('<i',v)
    if t==6: return struct.pack('<f',v)
    if t==7: return struct.pack('<?',v)
    if t==9:
        et, vals = v
        out = struct.pack('<I',et)+struct.pack('<Q',len(vals))
        for x in vals: out += enc_val(et, x)
        return out
    raise ValueError(t)

ALIGN=32
out = bytearray()
out += b'GGUF' + struct.pack('<I',3) + struct.pack('<Q',len(tensors)) + struct.pack('<Q',len(kvs))
for k,t,v in kvs:
    out += enc_str(k) + struct.pack('<I',t) + enc_val(t,v)
# tensor infos with offsets
data_blobs=[]
off=0
infos=bytearray()
for name, dims, arr in tensors:
    blob = arr.tobytes(order='C')
    infos += enc_str(name) + struct.pack('<I',len(dims))
    for d in dims: infos += struct.pack('<Q',d)
    infos += struct.pack('<I',0) + struct.pack('<Q',off)
    data_blobs.append(blob)
    off += len(blob)
    pad = (-off) % ALIGN
    off += pad
out += infos
out += b'\x00' * ((-len(out)) % ALIGN)
for i, blob in enumerate(data_blobs):
    out += blob
    out += b'\x00' * ((-len(blob)) % ALIGN)
dst=os.path.join(MODELS, 'synth512.F32.gguf')
with open(dst,'wb') as f: f.write(out)
print('wrote', dst, len(out), 'bytes')
