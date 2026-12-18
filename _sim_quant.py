"""Simulate C++ weight-only quantization in the PyTorch reference and compare against the C++ dump."""
import importlib.util
import struct

import numpy as np
import torch
import torch.nn.functional as F

DUMP = r"E:/tmp/dflash_dump.bin"
HF_DIR = r"E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF"
REF_PY = r"C:\Users\27128\AppData\Local\Temp\dflash_model.py"

data = open(DUMP, "rb").read()
hdr = struct.unpack_from("<10i", data, 0)
prompt_n, num_taps, hidden, blk, num_layers, k, rows, pos, anchor, mask_id = hdr
o = 40 + 4 * prompt_n
taps = np.frombuffer(data[o:o + 2 * prompt_n * num_taps * hidden], dtype=np.uint16).copy().reshape(
    prompt_n, num_taps * hidden)
o2 = o + 2 * prompt_n * num_taps * hidden
total_slots = num_layers + 11
stages = np.frombuffer(data[o2:o2 + 2 * total_slots * blk * hidden], dtype=np.uint16).copy()
S16 = torch.from_numpy(stages).view(torch.bfloat16).reshape(total_slots, blk, hidden).cuda()
CPP = [S16[i].float().cpu() for i in range(num_layers + 1)]  # residual slots 1..num_layers + slot0 embed
CPP_LAYER = [S16[i + 1].float().cpu() for i in range(num_layers)]

spec = importlib.util.spec_from_file_location("dm", REF_PY)
dm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dm)
model = dm.DFlash2DraftModel.from_pretrained(HF_DIR, dtype=torch.bfloat16, device_map="cuda")
model.eval()
cfg = model.config
theta = 10000000.0
inv = 1.0 / (theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device="cuda") / cfg.head_dim))
model.rotary_emb.inv_freq = inv
model.rotary_emb.original_inv_freq = inv
cfg.rope_theta = theta

bf16_state = {n: p.detach().clone() for n, p in model.named_parameters() if p.dtype == torch.bfloat16}


def qdq(W, g, bits=4):
    rows, cols = W.shape
    Wf = W.float().reshape(rows, cols // g, g)
    amax = Wf.abs().amax(-1, keepdim=True)
    qmax = 7 if bits == 4 else 127
    s = (amax / qmax).to(torch.float16).float()
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(Wf / s).clamp(-(qmax + 1), qmax)
    return (q * s).reshape(rows, cols).to(W.dtype)


def apply_quant(bits, g_default=128, g_heavy=32):
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.data.copy_(bf16_state[n])
        def q_(name, g):
            mod = dict(model.named_modules())[name]
            mod.weight.data.copy_(qdq(mod.weight.data, g, bits))
        q_("fc", g_default)
        for i in range(len(model.layers)):
            L = f"layers.{i}"
            q_(f"{L}.attention_conv.kernel_projection", g_default)
            q_(f"{L}.mlp_conv.kernel_projection", g_default)
            q_(f"{L}.self_attn.q_proj", g_default)
            q_(f"{L}.self_attn.k_proj", g_default)
            q_(f"{L}.self_attn.v_proj", g_default)
            q_(f"{L}.self_attn.o_proj", g_heavy)
            q_(f"{L}.mlp.gate_proj", g_heavy)
            q_(f"{L}.mlp.up_proj", g_heavy)
            q_(f"{L}.mlp.down_proj", g_heavy)


def hstats(a, b):
    a = a.float().cpu()
    b = b.float().cpu()
    d = (a - b).abs()
    return (a.norm().item(), b.norm().item(), (d.norm() / a.norm().clamp_min(1e-9)).item(),
            F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())


t = torch.from_numpy(taps).view(torch.bfloat16).reshape(1, prompt_n, -1).cuda()
noise_all = S16[0].unsqueeze(0).cuda()
position_ids = torch.arange(prompt_n + blk, device="cuda").unsqueeze(0)


class CC:
    def update(self, k_, v_, l_, cache_kwargs=None):
        return k_, v_
    def get_seq_length(self, layer_idx=0):
        return 0


def run():
    captured = {}
    hooks = []
    for i, ly in enumerate(model.layers):
        def hk(mod, inp, out, i=i):
            o_ = out[0] if isinstance(out, (tuple, list)) else out
            captured[i] = o_.detach().float().cpu()
        hooks.append(ly.register_forward_hook(hk))
    with torch.inference_mode():
        out = model(target_hidden=t, noise_embedding=noise_all, position_ids=position_ids,
                    attention_mask=None, past_key_values=CC(), use_cache=True)
    for h in hooks:
        h.remove()
    return out[0].detach().float() if out.dim() == 3 else out.detach().float(), captured


def apply_mix(spec_map):
    """spec_map: dict of group -> bits ('attn', 'conv', 'o', 'mlp', 'fc', 'sel')."""
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.data.copy_(bf16_state[n])
        mods = dict(model.named_modules())
        def q_(name, g, bits):
            mod = mods[name]
            mod.weight.data.copy_(qdq(mod.weight.data, g, bits))
        def b(key):
            return spec_map.get(key, 0)
        if b('fc'):
            q_("fc", 128, b('fc'))
        if b('sel'):
            q_("candidate_selector.hidden_projection", 128, b('sel'))
        for i in range(len(model.layers)):
            L = f"layers.{i}"
            for nm in ("attention_conv.kernel_projection", "mlp_conv.kernel_projection"):
                if b('conv'):
                    q_(f"{L}.{nm}", 128, b('conv'))
            for nm in ("q_proj", "k_proj", "v_proj"):
                if b('attn'):
                    q_(f"{L}.self_attn.{nm}", 128, b('attn'))
            if b('o'):
                q_(f"{L}.self_attn.o_proj", 32, b('o'))
            for nm in ("gate_proj", "up_proj"):
                b_ = b('mlp_gu') or b('mlp')
                if b_:
                    q_(f"{L}.mlp.{nm}", 32, b_)
            b_ = b('mlp_down') or b('mlp')
            if b_:
                q_(f"{L}.mlp.down_proj", 32, b_)


# baseline bf16 run
apply_mix({})
bf_final, bf_cap = run()
bf_final = bf_final.cpu()
bf_cap = {k: v.cpu() for k, v in bf_cap.items()}
print(f"bf16 final norm={bf_final.norm().item():.2f}")

MIXES = [
    ("base_all8_mlp4", dict(fc=8, sel=4, conv=8, attn=8, o=8, mlp=4)),
    ("base_o4", dict(fc=8, sel=4, conv=8, attn=8, o=4, mlp=4)),
    ("base_o8_down8", dict(fc=8, sel=4, conv=8, attn=8, o=8, mlp=4, mlp_down=8)),
    ("base_o8_gu8", dict(fc=8, sel=4, conv=8, attn=8, o=8, mlp=4, mlp_gu=8)),
    ("base_o8_down4_gu4_g16?", dict(fc=8, sel=4, conv=8, attn=8, o=8, mlp=4)),
]
for tag, m in MIXES:
    apply_mix(m)
    final, cap = run()
    r = hstats(final, bf_final)
    per = " ".join(f"{hstats(cap[i], bf_cap[i])[3]:.3f}" for i in range(len(model.layers)))
    print(f"{tag:22s} final_cos={r[3]:.4f} rel={r[2]:.4f} norm={r[0]:.0f} layer_cos=[{per}]")