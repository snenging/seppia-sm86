import importlib.util
import struct

import numpy as np
import torch

data = open(r"E:/tmp/dflash_dump.bin", "rb").read()
hdr = struct.unpack_from("<10i", data, 0)
prompt_n, num_taps, hidden, blk, num_layers, k, rows, pos, anchor, mask_id = hdr
o = 40 + 4 * prompt_n
taps = np.frombuffer(data[o:o + 2 * prompt_n * num_taps * hidden], dtype=np.uint16).copy().reshape(prompt_n, num_taps * hidden)
o2 = o + 2 * prompt_n * num_taps * hidden
slots = num_layers + 11
stages = np.frombuffer(data[o2:o2 + 2 * slots * blk * hidden], dtype=np.uint16).copy()
S16 = torch.from_numpy(stages).view(torch.bfloat16).reshape(slots, blk, hidden)
S = S16.float()
spec = importlib.util.spec_from_file_location("dm", r"C:\Users\27128\AppData\Local\Temp\dflash_model.py")
dm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dm)
m = dm.DFlash2DraftModel.from_pretrained(r"E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF", dtype=torch.bfloat16, device_map="cuda")
m.eval()
inv = 1.0 / (1e7 ** (torch.arange(0, 128, 2, dtype=torch.float32, device="cuda") / 128))
m.rotary_emb.inv_freq = inv
m.rotary_emb.original_inv_freq = inv
m.config.rope_theta = 1e7
t = torch.from_numpy(taps).view(torch.bfloat16).reshape(1, prompt_n, -1).cuda()
noise = S16[0].unsqueeze(0).cuda()
pos_ids = torch.arange(prompt_n + blk, device="cuda").unsqueeze(0)
base = num_layers + 1
inp = m.layers[0]
sa = inp.self_attn
with torch.inference_mode():
    h0 = inp.input_layernorm(noise)
    h_pre, _ = inp.attention_conv.prepare(h0)
    q = sa.q_proj(h_pre).view(1, blk, -1, 128)
    qn = sa.q_norm(q).transpose(1, 2)  # [1,32,8,128]
    cos, sin = m.rotary_emb(noise, pos_ids)
    qs, ks = cos[..., -blk:, :], sin[..., -blk:, :]
    qrope = qn * qs + dm.rotate_half(qn) * ks  # [1,32,8,128]
    cpp = S[base + 3].reshape(blk, -1)[:, :32 * 128].cpu()
    qa = qrope.transpose(1, 2).reshape(blk, -1).cpu()
    qb = qrope.reshape(-1).reshape(blk, -1).cpu()
    for nm, x in [("tok-head-dim", qa), ("head-tok-dim", qb)]:
        cosv = torch.nn.functional.cosine_similarity(x.flatten(), cpp.flatten(), dim=0).item()
        print(nm, "cos", cosv, "rel", ((x - cpp).norm() / x.norm()).item())
    # also try pre-rope and other rope conventions
    qcat = qn.transpose(1, 2).reshape(blk, -1).cpu()
    print("pre-rope cos:", torch.nn.functional.cosine_similarity(qcat.flatten(), cpp.flatten(), dim=0).item())
    # inverse-rope the C++ q to recover pre-rope q, compare against python q_norm(q_proj)
    cppq = cpp.view(blk, 32, 128)
    cpos = torch.arange(prompt_n, prompt_n + blk, device="cpu").float()[:, None]
    freqs = cpos * inv.cpu()[None, :]  # [blk, 64]
    c_, s_ = torch.cos(freqs), torch.sin(freqs)
    x0, x1 = cppq[..., :64], cppq[..., 64:]
    c_ = c_.unsqueeze(1)
    s_ = s_.unsqueeze(1)
    pre0 = x0 * c_ + x1 * s_
    pre1 = -x0 * s_ + x1 * c_
    cpp_pre = torch.cat([pre0, pre1], dim=-1)  # [blk, 32, 128]
    py_pre = qn[0].transpose(0, 1).cpu()  # [blk, 32, 128]
    cos_th = torch.nn.functional.cosine_similarity(cpp_pre.flatten(0, 1), py_pre.flatten(0, 1), dim=-1)
    print("per-(tok,head) cos after inv-rope: min/mean/max",
          cos_th.min().item(), cos_th.mean().item(), cos_th.max().item())
    print("cos matrix (tok x head), rounded:")
    mth = cos_th.reshape(blk, 32)
    for r in range(blk):
        print(" ".join(f"{v:+.2f}" for v in mth[r].tolist()))
    # also per-dim cos to check any rotation reversal
    a = cpp_pre.reshape(-1, 128)
    b = py_pre.reshape(-1, 128)
    cd = torch.nn.functional.cosine_similarity(a, b, dim=0)
    print("per-dim cos first 16:", [round(v, 2) for v in cd[:16].tolist()])
    print("per-dim cos 64..80:", [round(v, 2) for v in cd[64:80].tolist()])