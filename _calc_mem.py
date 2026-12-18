import struct
p = r'E:/LM_models/SC117/Qwen3.8-27B-Uncensored-FIT-GGUF/Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf'
f = open(p, 'rb')
assert f.read(4) == b'GGUF'
ver, = struct.unpack('<I', f.read(4))
n_t, n_kv = struct.unpack('<QQ', f.read(16))
def rstr():
    n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf-8', 'replace')
def rval(t):
    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t in sz: f.read(sz[t])
    elif t == 8: rstr()
    elif t == 9:
        et, n = struct.unpack('<IQ', f.read(12))
        for _ in range(n): rval(et)
for _ in range(n_kv):
    k = rstr(); t, = struct.unpack('<I', f.read(4)); rval(t)
ts = []
for _ in range(n_t):
    name = rstr()
    nd, = struct.unpack('<I', f.read(4))
    ne = struct.unpack('<%dQ' % nd, f.read(8 * nd))
    tt, off = struct.unpack('<IQ', f.read(12))
    ts.append((name, ne, tt))
QK = {12: 256, 13: 256, 14: 256, 21: 256, 23: 256, 0: 4}
TB = {12: 448, 13: 320, 14: 384, 21: 272, 23: 320, 0: 0}
BLK = {12: 144, 13: 176, 14: 210, 21: 110, 23: 136, 0: 0}
raw_tot = 0; exp_tot = 0
by = {}
for name, ne, tt in ts:
    dims = list(ne)
    rows = dims[1] if len(dims) > 1 else 1
    cols = dims[0]
    if tt == 0:
        rb = cols * 4 * rows
        sb = rb
    else:
        rb = cols // QK[tt] * BLK[tt] * rows
        keep = ('.ffn_down.weight' in name) or name == 'output.weight' or name.startswith('token_embd')
        sb = rb if keep else (rows // 16) * (cols // 32) * TB[tt] + rows * 4
    raw_tot += rb; exp_tot += sb
    k = (tt,)
    a = by.setdefault(k, [0, 0, 0]); a[0] += rb; a[1] += sb; a[2] += 1
print('raw MiB %.0f  expected s8tc MiB %.0f' % (raw_tot / 2**20, exp_tot / 2**20))
for k, v in sorted(by.items()):
    print(k, 'n=%d raw=%.0f exp=%.0f MiB' % (v[2], v[0] / 2**20, v[1] / 2**20))