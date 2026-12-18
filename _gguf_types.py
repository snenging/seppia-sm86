import struct, sys, collections
p = sys.argv[1]
f = open(p, 'rb')
assert f.read(4) == b'GGUF'
ver, = struct.unpack('<I', f.read(4))
n_tensors, n_kv = struct.unpack('<QQ', f.read(16))
SC = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def rstr():
    n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf-8', 'replace')
def skip(t):
    if t == 8: rstr(); return
    if t == 9:
        at, n = struct.unpack('<IQ', f.read(12))
        if at == 8:
            for _ in range(n): rstr()
        else: f.read(SC[at]*n)
        return
    f.read(SC[t])
for i in range(n_kv):
    k = rstr(); t, = struct.unpack('<I', f.read(4)); skip(t)
sz = collections.defaultdict(int)
bps = {0: 4, 21: 110/256, 23: 136/256, 13: 176/256, 12: 144/256, 14: 210/256}
iq3 = []
for i in range(n_tensors):
    nm = rstr(); nd, = struct.unpack('<I', f.read(4))
    dims = struct.unpack('<%dQ' % nd, f.read(8*nd))
    tt, = struct.unpack('<I', f.read(4)); off, = struct.unpack('<Q', f.read(8))
    ne = 1
    for d in dims: ne *= d
    sz[tt] += ne * bps[tt]
    if tt == 21:
        iq3.append((nm, dims, ne))
print('approx MiB by type:', {k: round(v/2**20) for k, v in sz.items()})
for nm, dims, ne in iq3:
    print(nm, dims, round(ne/1e6, 1))