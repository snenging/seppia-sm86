import json, os, subprocess, sys, time, urllib.request

qr = r'E:/AID/Xengines/seppia-qwen38'
exe = qr + '/build/sm86/seppia.exe'
model = r'E:/LM_models/SC117/Qwen3.8-27B-Uncensored-FIT-GGUF/Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf'
drafter = r'E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF'

port = sys.argv[1]
kv = sys.argv[2] if len(sys.argv) > 2 else 'seal4'
use_spec = (sys.argv[3] if len(sys.argv) > 3 else '1') == '1'
filler_n = int(sys.argv[4]) if len(sys.argv) > 4 else 560
max_new = int(sys.argv[5]) if len(sys.argv) > 5 else 32
tag = sys.argv[6] if len(sys.argv) > 6 else 'seal'

logp = r'/tmp/q38_seal_%s_%s.log' % (tag, port)
env = os.environ.copy()
if not use_spec:
    env['QWEN38_NO_SPEC'] = '1'
env['QWEN38_STATS'] = '1'

cmd = [exe, 'serve', model, '--ctx', '4096', '--port', port, '--no-vision',
       '--kv-grow', 'off', '--quant', 'kv=' + kv, '--log-level', 'INFO']
if use_spec:
    cmd += ['--drafter-path', drafter]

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
        if 'spec disabled' in txt or 'qwen38: ready' in txt:
            ready = True
            break
        if 'check failed' in txt or '[error]' in txt:
            break
    if not ready:
        print('NOT READY:\n' + open(logp, 'r', encoding='utf-8', errors='replace').read()[-1200:])
        raise SystemExit(1)
    print('ready in %.1fs spec=%s kv=%s' % (time.time() - t0, use_spec, kv))
    lines = ['The secret code is 7391. Remember it.']
    for i in range(filler_n):
        lines.append('Filler line %d: the river runs past the old stone bridge.' % i)
    lines.append('Question: what is the secret code? Reply with just the four digits.')
    prompt = '\n'.join(lines)
    b = {'model': 'qwen3.8-27b', 'messages': [{'role': 'user', 'content': prompt}],
         'max_tokens': max_new, 'temperature': 0.0, 'stream': False, 'reasoning_effort': 'low'}
    r = urllib.request.Request('http://127.0.0.1:%s/v1/chat/completions' % port,
                               data=json.dumps(b).encode(),
                               headers={'Content-Type': 'application/json'}, method='POST')
    t1 = time.time()
    o = json.loads(urllib.request.urlopen(r, timeout=240).read())
    dt = time.time() - t1
    tm = o.get('timings', {})
    msg = o['choices'][0]['message']
    content = msg.get('content') or ''
    reasoning = msg.get('reasoning_content') or ''
    alltext = reasoning + '\n' + content
    print('wall=%.2f prompt_n=%s prompt_ms=%s pred=%s pred_n=%s rounds=%s acc=%s' % (
        dt, tm.get('prompt_n'), tm.get('prompt_ms'), tm.get('predicted_per_second'),
        tm.get('predicted_n'), tm.get('spec_rounds'), tm.get('draft_n_accepted')))
    print('content:', repr(content)[:300])
    print('reason:', repr(reasoning)[:300])
    print('has_code=%s' % ('7391' in alltext))
finally:
    try:
        p.terminate()
        p.wait(timeout=3)
    except Exception:
        p.kill()
    f.close()