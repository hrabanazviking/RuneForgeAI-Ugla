# Uniform-importance imatrix GGUF writer (T2 IQ fixture corpus).
# llama-quantize requires an imatrix for the IQ1/IQ2 family; no llama-imatrix
# binary exists in the pinned llama.cpp build tree, so this writes a
# synthetic uniform imatrix (in_sum2 = 1.0, counts = 1 per weight tensor)
# in the exact GGUF layout common/imatrix-loader.cpp reads. Uniform
# importance is sufficient: the fixtures exist to exercise tensor types and
# dequant fidelity, not to tune quantization quality. See FIXTURES.md.
import struct, sys
import numpy as np
sys.path.insert(0,'/tmp')
from gguf_tools import parse
src_path, dst = sys.argv[1], sys.argv[2]
info = parse(src_path)
tensors=[]
for t in info['tensors']:
    if len(t['dims'])==2:
        n=t['dims'][0]
        tensors.append((t['name']+'.in_sum2', [n], np.full((n,), 1.0, dtype=np.float32)))
        tensors.append((t['name']+'.counts', [1], np.full((1,), 1.0, dtype=np.float32)))
def enc_str(s):
    b=s.encode('utf-8'); return struct.pack('<Q',len(b))+b
kvs=[('imatrix.datasets',9,(8,['synthetic-uniform'])),('imatrix.chunk_count',4,1),('imatrix.chunk_size',4,512)]
def enc_val(t,v):
    if t==8: return enc_str(v)
    if t==4: return struct.pack('<I',v)
    if t==9:
        et,vals=v; out=struct.pack('<I',et)+struct.pack('<Q',len(vals))
        for x in vals: out+=enc_val(et,x)
        return out
    raise ValueError(t)
ALIGN=32
out=bytearray()
out += b'GGUF' + struct.pack('<I',3) + struct.pack('<Q',len(tensors)) + struct.pack('<Q',len(kvs))
for k,t,v in kvs: out += enc_str(k)+struct.pack('<I',t)+enc_val(t,v)
infos=bytearray(); blobs=[]; off=0
for name, dims, arr in tensors:
    blob=arr.tobytes(); infos += enc_str(name)+struct.pack('<I',len(dims))
    for d in dims: infos += struct.pack('<Q',d)
    infos += struct.pack('<I',0)+struct.pack('<Q',off)
    blobs.append(blob); off += len(blob) + ((-len(blob))%ALIGN)
out += infos
out += b'\x00'*((-len(out))%ALIGN)
for i,b in enumerate(blobs):
    out += b
    out += b'\x00'*((-len(b))%ALIGN)
open(dst,'wb').write(out)
print('wrote', dst, len(out), 'tensors:', len(tensors))
