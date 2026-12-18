import os, subprocess, sys, time

qr = r'E:/AID/Xengines/seppia-qwen38'
exe = qr + '/build/sm86/seppia.exe'
model = r'E:/LM_models/SC117/Qwen3.8-27B-Uncensored-FIT-GGUF/Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf'
drafter = r'E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF'

port = sys.argv[1]
ctx = sys.argv[2]
kv = sys.argv[3] if len(sys.argv) > 3 else 'seal4'
tag = sys.argv[4] if len(sys.argv) > 4 else 'm'

logp = r'/tmp/q38_mem_%s_%s.log' % (tag, port)
f = open(logp, 'wb')
cmd = [exe, 'serve', model, '--ctx', ctx, '--port', port, '--no-vision',
       '--kv-grow', 'off', '--quant', 'kv=' + kv, '--log-level', 'INFO']
if len(sys.argv) <= 5 or sys.argv[5] != '0':
    cmd += ['--drafter-path', drafter]
p = subprocess.Popen(cmd, cwd=qr, stdout=f, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    ready = False
    while time.time() - t0 < 180:
        time.sleep(0.5)
        try:
            txt = open(logp, 'r', encoding='utf-8', errors='replace').read()
        except Exception:
            continue
        if 'qwen38: ready' in txt:
            ready = True
            break
        if 'check failed' in txt or '[error]' in txt or 'does not fit' in txt:
            break
    txt = open(logp, 'r', encoding='utf-8', errors='replace').read()
    for line in txt.splitlines():
        if ('vram free=' in line or 'qwen38: ready' in line or
                'prefill chunk=' in line or 'dflash2: loaded' in line or
                'does not fit' in line or 'check failed' in line):
            print(line)
    if ready:
        free = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            text=True).strip()
        print('nvidia-smi free MiB:', free)
        import json, urllib.request
        try:
            st = json.loads(urllib.request.urlopen(
                'http://127.0.0.1:%s/v1/stats' % port, timeout=10).read())
            gpu = st.get('gpu', {})
            kv = st.get('kv', {})
            used = gpu.get('vram_used_bytes')
            total = gpu.get('vram_total_bytes')
            if used and total:
                print('stats vram_used=%.1f MiB -> cuda_free=%.1f MiB (total=%.1f MiB)' % (
                    used / (1 << 20), (total - used) / (1 << 20), total / (1 << 20)))
            print('stats kv_format=%s kv_mib=%.1f max_ctx=%s chunk=%s drafter=%s' % (
                kv.get('format'), (kv.get('bytes') or 0) / (1 << 20), kv.get('max_tokens'),
                st.get('prefill_chunk_tokens'), (st.get('drafter') or {}).get('kind')))
        except Exception as e:
            print('stats query failed:', e)
    else:
        print('NOT READY')
finally:
    try:
        p.terminate()
        p.wait(timeout=3)
    except Exception:
        p.kill()
    f.close()