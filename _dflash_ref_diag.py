"""Layer-0 operator-level comparison: C++ (int4) drafter dump vs PyTorch reference (bf16)."""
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
S = {}


def slot_flat(idx, d):
    """C++ dbg_snap wrote blk*d contiguous bf16 values at slot idx."""
    return S16.view(-1)[idx * blk * hidden: idx * blk * hidden + blk * d].reshape(blk, d).float().cpu()


def stats(name, ref, cpp):
    r = ref.float().cpu().reshape(-1)
    c = cpp.float().cpu().reshape(-1)
    d = (r - c).abs()
    rel = (d.norm() / r.norm().clamp_min(1e-9)).item()
    cos = F.cosine_similarity(r, c, dim=0).item()
    print(f"{name:14s} ref_norm={r.norm().item():.4f} cpp_norm={c.norm().item():.4f} "
          f"maxdiff={d.max().item():.4g} rel={rel:.4g} cos={cos:.4f} exact={(r==c).float().mean().item():.3f}")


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

t = torch.from_numpy(taps).view(torch.bfloat16).reshape(1, prompt_n, -1).cuda()
noise = S16[0].unsqueeze(0).cuda()
position_ids = torch.arange(prompt_n + blk, device="cuda").unsqueeze(0)
inp = model.layers[0]
sa = inp.self_attn
base = num_layers + 1
with torch.inference_mode():
    target_hidden = model.hidden_norm(model.fc(t))
    pe = model.rotary_emb(noise, position_ids)
    h0 = inp.input_layernorm(noise)
    stats("l0 input_norm", h0, slot_flat(base + 0, hidden))
    proj = inp.attention_conv.kernel_projection(h0)[0]
    stats("l0 conv_proj", proj, slot_flat(base + 1, proj.shape[-1]))
    h_pre, kernel = inp.attention_conv.prepare(h0)
    stats("l0 conv_prepare", h_pre, slot_flat(base + 2, hidden))

    q = sa.q_proj(h_pre).view(1, blk, -1, 128)
    qn = sa.q_norm(q).transpose(1, 2)
    k_noise = sa.k_proj(h_pre)
    v_noise = sa.v_proj(h_pre)
    q_flat_pre = qn[0].transpose(0, 1).reshape(blk, -1)
    stats("l0 q(pre-rope)", q_flat_pre, slot_flat(base + 3, 4096))  # NOTE: cpp slot is post-rope
    cos_, sin_ = pe
    qr = qn * cos_[..., -blk:, :] + dm.rotate_half(qn) * sin_[..., -blk:, :]
    stats("l0 q(post-rope)", qr[0].transpose(0, 1).reshape(blk, -1), slot_flat(base + 3, 4096))
    # k: need rope at positions prompt_n..prompt_n+blk-1
    kn = sa.k_norm(k_noise.view(1, blk, -1, 128).transpose(1, 2)) if False else None
    k4 = k_noise.view(1, blk, -1, 128)
    # norm then rope with positions of the noise rows
    pe_full = model.rotary_emb(noise, position_ids)
    kn = sa.k_norm(k4)
    # apply rope on noise k rows using positions prompt_n.. (last blk positions of cos_/sin_)
    kn_t = kn.transpose(1, 2)
    kn_r = kn_t * cos_[..., -blk:, :] + dm.rotate_half(kn_t) * sin_[..., -blk:, :]
    stats("l0 k(post-rope)", kn_r[0].transpose(0, 1).reshape(blk, -1), slot_flat(base + 4, 1024))
    stats("l0 v(noise)", v_noise[0], slot_flat(base + 5, 1024))

    # full attention (context from target_hidden + noise block)
    k_ctx = sa.k_proj(target_hidden)
    v_ctx = sa.v_proj(target_hidden)
    kk = torch.cat([k_ctx, k_noise], dim=1).view(1, prompt_n + blk, -1, 128)
    vv = torch.cat([v_ctx, v_noise], dim=1).view(1, prompt_n + blk, -1, 128)
    kk = sa.k_norm(kk).transpose(1, 2)
    vv = vv.transpose(1, 2)
    q_full = qn  # [1,32,8,128]
    qq = q_full * cos_[..., -blk:, :] + dm.rotate_half(q_full) * sin_[..., -blk:, :]
    kk = kk * cos_ + dm.rotate_half(kk) * sin_
    mask = dm._attention_mask(qq, kk, is_causal=False, sliding_window=2048)
    attn = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, scale=sa.scaling, enable_gqa=True)
    attn_out = attn.transpose(1, 2).reshape(1, blk, -1)[0]
    stats("l0 attn_out", attn_out, slot_flat(base + 6, 4096))
    o_out = sa.o_proj(attn_out.unsqueeze(0))
    stats("l0 o_proj", o_out[0], slot_flat(base + 7, hidden))
    attn_fin = inp.attention_conv.finish(o_out, kernel)
    res_attn = noise + attn_fin
    stats("l0 residual1", res_attn[0], slot_flat(base + 8, hidden))
    h1 = inp.post_attention_layernorm(res_attn)
    stats("l0 post_attn", h1[0], slot_flat(base + 9, hidden))

    # full model residuals (slots 1..num_layers)
    captured = {}
    hooks = [ly.register_forward_hook(
        lambda mod, i_, out_, i=i: captured.__setitem__(i, (out_.detach().clone() if torch.is_tensor(out_) else out_[0].detach().clone())))
        for i, ly in enumerate(model.layers)]
    cc = type("C", (), {"update": lambda self, k_, v_, l_, cache_kwargs=None: (k_, v_), "get_seq_length": lambda self, layer_idx=0: 0})()
    out = model(target_hidden=t, noise_embedding=noise, position_ids=position_ids, attention_mask=None, past_key_values=cc, use_cache=True)
    for i in range(num_layers):
        stats(f"layer{i} residual", captured[i][0], slot_flat(i + 1, hidden))
    print("py out absmax", out.float().abs().max().item(), "norm", out.float().norm().item())