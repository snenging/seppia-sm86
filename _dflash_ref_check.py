"""Compare the C++ DFlash2 drafter against the reference Python implementation.

Reads a dump produced with QWEN38_SPEC_DUMP=<file> (hidden residual after embedding + after each
draft layer, prompt taps, unary candidates) and re-runs the first draft pass in PyTorch with the
bf16 safetensors checkpoint, then compares layer by layer.
"""
import importlib.util
import struct
import sys

import numpy as np
import torch

DUMP = sys.argv[1] if len(sys.argv) > 1 else r"E:/tmp/dflash_dump.bin"
HF_DIR = r"E:/LM_models/z-lab/Qwen3.8-27B-DFlash2-HF"
REF_PY = r"C:\Users\27128\AppData\Local\Temp\dflash_model.py"

data = open(DUMP, "rb").read()
off = 0
hdr = struct.unpack_from("<10i", data, off)
off += 40
prompt_n, num_taps, hidden, blk, num_layers, k, rows, pos, anchor, mask_id = hdr
print("hdr:", hdr)


def take(nbytes):
    global off
    b = data[off:off + nbytes]
    off += nbytes
    return b


prompt_ids = np.frombuffer(take(4 * prompt_n), dtype=np.int32).copy()
taps = np.frombuffer(take(2 * prompt_n * num_taps * hidden), dtype=np.uint16).copy()
stages = np.frombuffer(take(2 * (num_layers + 1) * blk * hidden), dtype=np.uint16).copy()
cand_ids = np.frombuffer(take(4 * rows * k), dtype=np.int32).reshape(rows, k)
unary = np.frombuffer(take(4 * rows * k), dtype=np.float32).reshape(rows, k)
sel_tokens = np.frombuffer(take(4 * rows), dtype=np.int32)
print("prompt ids:", prompt_ids.tolist())
print("anchor:", anchor, "pos:", pos, "mask:", mask_id)
print("cpp sel tokens:", sel_tokens.tolist())
for r in range(min(rows, 3)):
    print("cpp row", r, "ids", cand_ids[r, :6].tolist(), "u", unary[r, :3].tolist())
print("remaining bytes:", len(data) - off)

t = torch.from_numpy(taps).view(torch.bfloat16).reshape(1, prompt_n, num_taps * hidden).cuda()
s_cpp = torch.from_numpy(stages).view(torch.bfloat16).reshape(num_layers + 1, blk, hidden).cuda()
print("stage0 row0 vs row1 maxdiff:", (s_cpp[0, 0].float() - s_cpp[0, 1].float()).abs().max().item(),
      "mask rows equal:", torch.equal(s_cpp[0, 1], s_cpp[0, 7]))

spec = importlib.util.spec_from_file_location("dflash_model", REF_PY)
dm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dm)

model = dm.DFlash2DraftModel.from_pretrained(HF_DIR, dtype=torch.bfloat16, device_map="cuda")
model.eval()
cfg = model.config
print("loaded: layers", cfg.num_hidden_layers, "hidden", cfg.hidden_size, "block", model.block_size,
      "is_causal?", [ly.self_attn.is_causal for ly in model.layers],
      "sliding", [ly.self_attn.sliding_window for ly in model.layers])


class SimpleCache:
    """Single-sample cache: first round is empty, update just stores/returns k,v."""

    def __init__(self):
        self.kv = {}

    def update(self, k, v, layer_idx, cache_kwargs=None):
        self.kv[layer_idx] = (k, v)
        return k, v

    def get_seq_length(self, layer_idx=0):
        return 0 if not self.kv else self.kv[layer_idx][0].shape[-2]


captured = {}


def make_hook(idx):
    def hook(mod, inp, out):
        captured[idx] = out.detach().clone() if torch.is_tensor(out) else out[0].detach().clone()
    return hook


handles = [ly.register_forward_hook(make_hook(i)) for i, ly in enumerate(model.layers)]

noise = s_cpp[0].unsqueeze(0)  # [1, blk, hidden]
position_ids = torch.arange(prompt_n + blk, device="cuda").unsqueeze(0)
cache = SimpleCache()
with torch.inference_mode():
    out = model(target_hidden=t, noise_embedding=noise, position_ids=position_ids,
                attention_mask=None, past_key_values=cache, use_cache=True)
out = out.float()[0]
print("out shape:", out.shape)
for i in range(num_layers):
    ref = captured[i].float()
    cpp = s_cpp[i + 1].float()
    d = (ref - cpp).abs()
    exact = (ref.to(torch.bfloat16) == s_cpp[i + 1]).float().mean().item()
    print("layer", i, "maxdiff", d.max().item(), "meandiff", d.mean().item(),
          "rel", (d.norm() / ref.norm()).item(), "exact_frac", exact,
          "ref_norm", ref.norm().item(), "cpp_norm", cpp.norm().item())


def rmsnorm(x, w, eps=1e-6):
    xf = x.float()
    v = xf.pow(2).mean(-1, keepdim=True)
    return (w.float() * (xf * torch.rsqrt(v + eps)).to(torch.bfloat16).float())


with torch.no_grad():
    cpp_final = rmsnorm(s_cpp[num_layers], model.norm.weight)
d = (out - cpp_final).abs()
print("final norm maxdiff", d.max().item(), "meandiff", d.mean().item(),
      "rel", (d.norm() / out.norm()).item())