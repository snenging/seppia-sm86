import json, os, subprocess, sys, time, urllib.request

qr = r'E:/AID/Xengines/seppia-qwen38'
exe = qr + '/build/sm86/seppia.exe'
model = os.environ.get('MODEL') or r'E:/LM_models/SC117/Qwen3.8-27B-Uncensored-FIT-GGUF/Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf'
drafter = r'E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF'
port = sys.argv[1] if len(sys.argv) > 1 else '8140'
extra_env = {}
for a in sys.argv[2:]:
    k, v = a.split('=', 1)
    extra_env[k] = v
logp = r'/tmp/q38_srun_%s.log' % port
env = os.environ.copy()
env.update(extra_env)
cmd = [exe, 'serve', model, '--drafter-path', drafter, '--ctx', os.environ.get('CTX', '4096'),
       '--port', port, '--no-vision', '--kv-grow', 'off', '--quant',
       'kv=' + extra_env.get('KV', os.environ.get('KV', 'fp8')), '--log-level', 'INFO']
f = open(logp, 'wb')
p = subprocess.Popen(cmd, cwd=qr, env=env, stdout=f, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    ready = False
    while time.time() - t0 < float(os.environ.get('WAIT', '240')):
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
        print('NOT READY:\n' + open(logp, 'r', encoding='utf-8', errors='replace').read()[-800:])
    else:
        print('ready in %.1fs' % (time.time() - t0))
        def ask(prompt, n=100):
            b = {'model': 'qwen3.8-27b', 'messages': [{'role': 'user', 'content': prompt}],
                 'max_tokens': n, 'temperature': 0.0, 'stream': False, 'reasoning_effort': os.environ.get('EFFORT', 'low')}
            r = urllib.request.Request('http://127.0.0.1:%s/v1/chat/completions' % port,
                                       data=json.dumps(b).encode(),
                                       headers={'Content-Type': 'application/json'}, method='POST')
            t1 = time.time()
            o = json.loads(urllib.request.urlopen(r, timeout=float(os.environ.get('ASK_TIMEOUT', '180'))).read())
            dt = time.time() - t1
            tm = o['timings']
            print('wall=%.2f prompt_n=%d prompt_ms=%.0f pred=%.1f pred_n=%d rounds=%s acc=%s' % (
                dt, tm['prompt_n'], tm['prompt_ms'], tm['predicted_per_second'], tm['predicted_n'],
                tm.get('spec_rounds'), tm.get('draft_n_accepted')))
            m=o['choices'][0]['message']; print('reason:', repr(m.get('reasoning_content'))[:300]); print('content:', repr(m.get('content'))[:200])
        ask(os.environ.get('PROMPT', 'What is 7*8? Answer with just the number.'), int(os.environ.get('MAXTOK', '60')))
        if not os.environ.get('PROMPT'):
            ask('Write a detailed essay about the ocean and its ecosystems.', 120)
        time.sleep(0.5)
        txt = open(logp, 'r', encoding='utf-8', errors='replace').read()
        for line in txt.splitlines():
            if 'spec round' in line or 'qwen38 stats' in line or 'DFlash2 drafter loaded' in line or 'spec selftest' in line or 'dbg j=' in line or 'spec dbg' in line or 'draft quality' in line or 'dflash2: loaded' in line:
                print(line)
finally:
    try:
        p.terminate()
        p.wait(timeout=3)
    except Exception:
        p.kill()
    f.close()
