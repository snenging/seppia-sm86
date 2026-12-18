import json, os, subprocess, sys, time, urllib.request

qr = r'E:/AID/Xengines/seppia-qwen38'
exe = qr + '/build/sm86/seppia.exe'
model = r'E:/LM_models/SC117/Qwen3.8-27B-Uncensored-FIT-GGUF/Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf'
drafter = r'E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF'

port = sys.argv[1]
filler_n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
ctx = sys.argv[3] if len(sys.argv) > 3 else '16384'
tag = sys.argv[4] if len(sys.argv) > 4 else 'verify'
logp = r'/tmp/q38_verify_%s_%s.log' % (tag, port)
env = os.environ.copy()
env['QWEN38_STATS'] = '1'
cmd = [exe, 'serve', model, '--ctx', ctx, '--port', port, '--no-vision',
       '--kv-grow', 'off', '--quant', 'kv=seal4', '--drafter-path', drafter,
       '--log-level', 'INFO']
f = open(logp, 'wb')
p = subprocess.Popen(cmd, cwd=qr, env=env, stdout=f, stderr=subprocess.STDOUT)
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
        if 'check failed' in txt or '[error]' in txt:
            break
    if not ready:
        print('NOT READY:\n' + open(logp, 'r', encoding='utf-8', errors='replace').read()[-1500:])
        raise SystemExit(1)
    for line in txt.splitlines():
        if 'prefill chunk=' in line:
            print(line)
    lines = ['The secret code is 7391. Remember it.']
    for i in range(filler_n):
        lines.append('Filler line %d: the river runs past the old stone bridge.' % i)
    lines.append('Question: what is the secret code? Reply with just the four digits.')
    prompt = '\n'.join(lines)
    b = {'model': 'qwen3.8-27b', 'messages': [{'role': 'user', 'content': prompt}],
         'max_tokens': 96, 'temperature': 0.0, 'stream': False, 'reasoning_effort': 'low'}
    r = urllib.request.Request('http://127.0.0.1:%s/v1/chat/completions' % port,
                               data=json.dumps(b).encode(),
                               headers={'Content-Type': 'application/json'}, method='POST')
    t1 = time.time()
    o = json.loads(urllib.request.urlopen(r, timeout=300).read())
    dt = time.time() - t1
    tm = o.get('timings', {})
    msg = o['choices'][0]['message']
    alltext = (msg.get('reasoning_content') or '') + '\n' + (msg.get('content') or '')
    print('ready=%.1fs wall=%.2f prompt_n=%s prompt_ms=%s tok/s=%.1f pred=%.1f has_code=%s content=%r' % (
        time.time() - t0, dt, tm.get('prompt_n'), tm.get('prompt_ms'),
        (tm.get('prompt_n', 0) * 1000.0 / tm.get('prompt_ms', 1.0)), tm.get('predicted_per_second', 0.0),
        '7391' in alltext, msg.get('content')))
finally:
    try:
        p.terminate()
        p.wait(timeout=3)
    except Exception:
        p.kill()
    f.close()