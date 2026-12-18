import json, os, subprocess, sys, time, urllib.request

qr = r'E:/AID/Xengines/seppia-qwen38'
exe = qr + '/build/sm86/seppia.exe'
model = r'E:/LM_models/SC117/Qwen3.8-27B-Uncensored-FIT-GGUF/Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf'
drafter = r'E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF'

ctx = sys.argv[1]
chunks = [int(x) for x in sys.argv[2].split(',')]
filler_n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
base_port = int(sys.argv[4]) if len(sys.argv) > 4 else 8160

lines = ['The secret code is 7391. Remember it.']
for i in range(filler_n):
    lines.append('Filler line %d: the river runs past the old stone bridge.' % i)
lines.append('Question: what is the secret code? Reply with just the four digits.')
prompt = '\n'.join(lines)


def post(port, messages, max_tokens):
    b = {'model': 'qwen3.8-27b', 'messages': messages, 'max_tokens': max_tokens,
         'temperature': 0.0, 'stream': False, 'reasoning_effort': 'low'}
    r = urllib.request.Request('http://127.0.0.1:%s/v1/chat/completions' % port,
                               data=json.dumps(b).encode(),
                               headers={'Content-Type': 'application/json'}, method='POST')
    return json.loads(urllib.request.urlopen(r, timeout=240).read())

for idx, chunk in enumerate(chunks):
    port = str(base_port + idx)
    logp = r'/tmp/q38_chunk_%d_%s.log' % (chunk, port)
    env = os.environ.copy()
    env['SEPPIA_PREFILL_CHUNK'] = str(chunk)
    cmd = [exe, 'serve', model, '--ctx', ctx, '--port', port, '--no-vision',
           '--kv-grow', 'off', '--quant', 'kv=seal4', '--drafter-path', drafter,
           '--log-level', 'INFO']
    f = open(logp, 'wb')
    p = subprocess.Popen(cmd, cwd=qr, env=env, stdout=f, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        ready = False
        chosen_line = ''
        while time.time() - t0 < 180:
            time.sleep(0.5)
            try:
                txt = open(logp, 'r', encoding='utf-8', errors='replace').read()
            except Exception:
                continue
            if 'qwen38: ready' in txt:
                ready = True
                break
            if 'check failed' in txt or '[error]' in txt:
                break
        txt = open(logp, 'r', encoding='utf-8', errors='replace').read()
        for line in txt.splitlines():
            if 'prefill chunk=' in line:
                chosen_line = line.strip()
        if not ready:
            print('CHUNK=%d NOT READY: %s' % (chunk, txt[-500:]))
            continue
        try:
            # warmup
            post(port, [{'role': 'user', 'content': 'hi'}], 2)
            res = []
            for rep in range(2):
                o = post(port, [{'role': 'user', 'content': prompt}], 2)
                tm = o.get('timings', {})
                pn = tm.get('prompt_n') or 0
                pms = tm.get('prompt_ms') or 0.0
                res.append((pn, pms))
            pn, pms = res[-1]
            tps = pn / (pms / 1000.0) if pms > 0 else 0.0
            tps1 = res[0][0] / (res[0][1] / 1000.0) if res[0][1] > 0 else 0.0
            print('CHUNK=%d log="%s" prompt_n=%d prefill_ms=%.1f (%.1f tok/s) rep1=%.1f ms (%.1f tok/s)' % (
                chunk, chosen_line, pn, pms, tps, res[0][1], tps1), flush=True)
        except Exception as e:
            print('CHUNK=%d log="%s" ERROR: %s' % (chunk, chosen_line, e), flush=True)
    finally:
        try:
            p.terminate()
            p.wait(timeout=3)
        except Exception:
            p.kill()
        f.close()