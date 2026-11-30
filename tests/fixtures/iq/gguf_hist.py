# GGUF header parser + tensor-type histogram tool for the T2 IQ fixture
# corpus. Presence of a tensor type is always proven from the parsed header
# with this tool, never assumed from a file name. See FIXTURES.md.
import struct, sys, json
import numpy as np

TYPES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',26:'I32',29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0'}

def parse(path):
    with open(path,'rb') as f: data=f.read()
    assert data[:4]==b'GGUF', 'bad magic'
    ver, = struct.unpack_from('<I', data, 4)
    tc, kc = struct.unpack_from('<QQ', data, 8)
    off=24
    def rd_str(o):
        n, = struct.unpack_from('<Q', data, o); o+=8
        s=data[o:o+n].decode('utf-8', 'replace'); return s, o+n
    def rd_val(o, t):
        if t==8: return rd_str(o)
        fmt={0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}[t]
        v, = struct.unpack_from(fmt, data, o); return v, o+struct.calcsize(fmt)
    kvs={}
    for _ in range(kc):
        k, off = rd_str(off)
        t, = struct.unpack_from('<I', data, off); off+=4
        if t==9:
            et, = struct.unpack_from('<I', data, off); off+=4
            n, = struct.unpack_from('<Q', data, off); off+=8
            vals=[]
            for _ in range(n):
                v, off = rd_val(off, et); vals.append(v)
            kvs[k]=vals
        else:
            v, off = rd_val(off, t); kvs[k]=v
    tensors=[]
    for _ in range(tc):
        name, off = rd_str(off)
        nd, = struct.unpack_from('<I', data, off); off+=4
        dims=[]
        for _ in range(nd):
            d, = struct.unpack_from('<Q', data, off); off+=8; dims.append(d)
        tt, = struct.unpack_from('<I', data, off); off+=4
        toff, = struct.unpack_from('<Q', data, off); off+=8
        tensors.append({'name':name,'dims':dims,'type':TYPES.get(tt,f'TYPE{tt}'),'type_id':tt,'offset':toff})
    return {'version':ver,'kvs':kvs,'tensors':tensors}

def histogram(path):
    info=parse(path)
    hist={}
    for t in info['tensors']: hist[t['type']]=hist.get(t['type'],0)+1
    return info, hist

if __name__=='__main__':
    for p in sys.argv[1:]:
        info, hist = histogram(p)
        print(p)
        print('  tensors:', len(info['tensors']), 'hist:', json.dumps(hist, sort_keys=True))
