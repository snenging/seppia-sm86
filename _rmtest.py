import json, subprocess, time, urllib.request, urllib.error, os
qr = r'E:/AID/Xengines/seppia-qwen38'
exe = qr + '/build/sm86/seppia.exe'
model = r'E:/LM_models/SC117/Qwen3.8-27B-Uncensored-FIT-GGUF/Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf'
drafter = r'E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF'
env = os.environ.copy(); env['QWEN38_ROW_MAJOR'] = '1'
logp = r'/tmp/q38_rm.log'
f = open(logp, 'wb')
p = subprocess.Popen([exe,'serve',model,'--drafter-path',drafter,'--ctx','4096','--port','8193','--no-vision','--kv-grow','off','--quant','kv=fp8','--log-level','INFO'], cwd=qr, env=env, stdout=f, stderr=subprocess.STDOUT)
try:
    t0=time.time()
    while time.time()-t0<90:
        time.sleep(0.5)
        t=open(logp,'r',encoding='utf-8',errors='replace').read()
        if 'qwen38: ready' in t or 'check failed' in t: break
    b={'model':'qwen3.8-27b','messages':[{'role':'user','content':'What is 7*8? Answer with just the number.'}],'max_tokens':30,'temperature':0.0,'stream':False,'reasoning_effort':'low'}
    r=urllib.request.Request('http://127.0.0.1:8193/v1/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'},method='POST')
    try:
        o=json.loads(urllib.request.urlopen(r,timeout=180).read())
        print('OK', o['choices'][0]['message'].get('content'), o.get('timings'))
    except urllib.error.HTTPError as e:
        print('HTTP', e.code, e.read().decode()[:800])
    time.sleep(0.5)
    print(open(logp,'r',encoding='utf-8',errors='replace').read()[-2500:])
finally:
    p.terminate()
    try: p.wait(timeout=3)
    except Exception: p.kill()
