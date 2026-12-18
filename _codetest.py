import json, os, subprocess, sys, time, urllib.request, urllib.error, re
qr = r'E:/AID/Xengines/seppia-qwen38'
exe = qr + '/build/sm86/seppia.exe'
env = os.environ.copy()
env.update({k: v for k, v in (a.split('=', 1) for a in sys.argv[1:])})
model = env.get('MODEL') or r'E:/LM_models/SC117/Qwen3.8-27B-Uncensored-FIT-GGUF/Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf'
tag = env.get('TAG', '')
drafter = r'E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF'
port = env.get('PORT', '8200')
logp = r'E:/tmp/q38_code%s.log' % tag
f = open(logp, 'wb')
p = subprocess.Popen([exe,'serve',model,'--drafter-path',drafter,'--ctx','4096','--port',port,'--no-vision','--kv-grow','off','--quant','kv=fp8','--log-level','INFO'], cwd=qr, env=env, stdout=f, stderr=subprocess.STDOUT)
try:
    t0 = time.time(); ready = False
    while time.time() - t0 < 180:
        time.sleep(0.5)
        t = open(logp, 'r', encoding='utf-8', errors='replace').read()
        if 'qwen38: ready' in t: ready = True; break
        if 'check failed' in t or '[error]' in t: break
    print('ready in %.1fs' % (time.time() - t0) if ready else 'NOT READY')
    if not ready:
        print(t[-600:]); sys.exit(1)
    prompts = [
        ("merge_intervals", "Write a Python function merge_intervals(intervals) that merges all overlapping intervals and returns the sorted result. Include only the code block."),
        ("lru_cache", "Implement a Python class LRUCache with capacity, get(key) and put(key, value) in O(1) time. Include only the code block."),
    ]
    for name, prompt in prompts:
        b = {'model':'qwen3.8-27b','messages':[{'role':'user','content':prompt}],'max_tokens':2000,'temperature':0.0,'stream':False,'reasoning_effort':'low'}
        r = urllib.request.Request('http://127.0.0.1:%s/v1/chat/completions' % port, data=json.dumps(b).encode(), headers={'Content-Type':'application/json'}, method='POST')
        t1 = time.time()
        o = json.loads(urllib.request.urlopen(r, timeout=300).read())
        dt = time.time() - t1
        tm = o['timings']; m = o['choices'][0]['message']
        print('=== %s: wall=%.2fs prompt_n=%d prompt_ms=%.0f pred=%.1f tok/s pred_n=%d rounds=%s acc=%s' % (
            name, dt, tm['prompt_n'], tm['prompt_ms'], tm['predicted_per_second'], tm['predicted_n'], tm.get('spec_rounds'), tm.get('draft_n_accepted')))
        print('reason_len=%d content_len=%d' % (len(m.get('reasoning_content') or ''), len(m.get('content') or '')))
        txt = m.get('content') or ''
        open(r'E:/tmp/code_%s%s.txt' % (name, tag), 'w', encoding='utf-8').write(txt)
        print(txt[:2500])
finally:
    try: p.terminate(); p.wait(timeout=3)
    except Exception: p.kill()
    f.close()

