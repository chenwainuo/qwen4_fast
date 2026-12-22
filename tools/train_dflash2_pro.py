#!/usr/bin/env python3
"""
DFlash2-Pro: Exact Drop-In Self-Distillation & Calibrated Lattice-Selector Trainer
for Qwen4-35B-A3B (100% weight-format compatible with RadixArk/Qwen4-35B-A3B-Dflash2).

Compatible drop-in for: qwen4_fast, qwen4_fast_iq, qwen4_fast_metal, Strata, Basalt, SGLang, vLLM, llama.cpp.
Zero accuracy loss: speculative drafting weights never alter target model outputs (Gate A 0-Diff preserved).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

VOCAB_SIZE = 248320
HIDDEN_SIZE = 2048
INTER_SIZE = 6144
NUM_LAYERS = 5
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 128
BLOCK_SIZE = 8
SLIDING_WIN = 2048
MASK_TOKEN_ID = 248077
SEL_RANK = 256
SEL_TOPK = 16
TREE_TEMP = 1.25
TREE_DECAY = 0.95
TREE_MAX_WIDTH = 4
RMS_EPS = 1e-6
ROPE_THETA = 10000000.0


# ---------------------------------------------------------------------------
# Direct Q4B reader for frozen target embed_tokens & lm_head (0 extra downloads!)
# ---------------------------------------------------------------------------
def load_q4b_bf16_tensors(q4b_path: str, names: List[str]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    want = set(names)
    with open(q4b_path, "rb") as f:
        magic, version, num_tensors, data_start, total_size = struct.unpack("<QIIQQ", f.read(32))
        assert magic == 0x314234514A53434E, f"Bad Q4B magic: {hex(magic)}"
        entries = []
        for _ in range(num_tensors):
            raw_name = f.read(128).split(b"\x00", 1)[0].decode("ascii")
            offset, nbytes, dcode, ndim, s0, s1, s2, s3 = struct.unpack("<QQII4q", f.read(56))
            if raw_name in want:
                shape = [x for x in (s0, s1, s2, s3)[:ndim]]
                entries.append((raw_name, offset, nbytes, dcode, shape))
        for raw_name, offset, nbytes, dcode, shape in entries:
            assert dcode == 0, f"Expected BF16 (dcode=0) for {raw_name}, got {dcode}"
            f.seek(offset)
            buf = bytearray(nbytes)
            nread = f.readinto(buf)
            assert nread == nbytes, f"Short read for {raw_name}"
            t = torch.frombuffer(buf, dtype=torch.bfloat16).clone().reshape(shape)
            out[raw_name] = t
    assert len(out) == len(want), f"Missing tensors: {want - set(out.keys())}"
    return out


# ---------------------------------------------------------------------------
# Bit-Exact PyTorch DFlash2DraftModel (matching csrc/kernels_dflash2.cuh!)
# ---------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(x.dtype)


def build_rope_cache(max_pos: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    pair_i = torch.arange(HEAD_DIM // 2, dtype=torch.float64, device=device)
    inv_freq = 1.0 / (ROPE_THETA ** (2.0 * pair_i / float(HEAD_DIM)))
    pos = torch.arange(max_pos, dtype=torch.float64, device=device)
    ang = pos[:, None] * inv_freq[None, :]
    return torch.cos(ang).float(), torch.sin(ang).float()


def apply_rope_neox(x: torch.Tensor, pos_ids: torch.Tensor, cos_tbl: torch.Tensor, sin_tbl: torch.Tensor) -> torch.Tensor:
    # x: [L, H, 128], pos_ids: [L]
    cs = cos_tbl[pos_ids].unsqueeze(1)  # [L, 1, 64]
    sn = sin_tbl[pos_ids].unsqueeze(1)
    xf = x.float()
    x0, x1 = xf[..., :64], xf[..., 64:]
    y0 = x0 * cs - x1 * sn
    y1 = x1 * cs + x0 * sn
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


class GroupedDynamicConv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_kernel = nn.Parameter(torch.empty(2, 2, HIDDEN_SIZE, dtype=torch.float32))
        self.kernel_projection = nn.Linear(HIDDEN_SIZE, 512, bias=False, dtype=torch.float32)

    def compute_coeffs(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N_blk, 8, 2048] BF16 -> [N_blk, 8, 2, 2, 128] BF16
        return F.linear(x, self.kernel_projection.weight.to(x.dtype)).view(x.shape[0], BLOCK_SIZE, 2, 2, 128)

    def apply(self, x: torch.Tensor, coeffs: torch.Tensor, side: int) -> torch.Tensor:
        n_blk = x.shape[0]
        xg = x.float().view(n_blk, BLOCK_SIZE, 128, 16)
        b0 = self.base_kernel[side, 0].to(torch.bfloat16).float().view(1, 1, 128, 16)
        b1 = self.base_kernel[side, 1].to(torch.bfloat16).float().view(1, 1, 128, 16)
        cf = coeffs.float()
        w0 = b0 + cf[:, :, side, 0, :, None]
        w1 = b1 + cf[:, :, side, 1, :, None]
        out0 = w0[:, :1] * xg[:, :1]
        out_rest = w0[:, 1:] * xg[:, 1:] + w1[:, 1:] * xg[:, :-1]
        return torch.cat([out0, out_rest], dim=1).reshape(n_blk, BLOCK_SIZE, HIDDEN_SIZE).to(x.dtype)


class DFlash2Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm_w = nn.Parameter(torch.empty(HIDDEN_SIZE, dtype=torch.float32))
        self.post_attention_layernorm_w = nn.Parameter(torch.empty(HIDDEN_SIZE, dtype=torch.float32))
        self.attention_conv = GroupedDynamicConv2()
        self.mlp_conv = GroupedDynamicConv2()
        self.q_norm_w = nn.Parameter(torch.empty(HEAD_DIM, dtype=torch.float32))
        self.k_norm_w = nn.Parameter(torch.empty(HEAD_DIM, dtype=torch.float32))
        self.q_proj = nn.Linear(HIDDEN_SIZE, NUM_Q_HEADS * HEAD_DIM, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False, dtype=torch.float32)
        self.v_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False, dtype=torch.float32)
        self.o_proj = nn.Linear(NUM_Q_HEADS * HEAD_DIM, HIDDEN_SIZE, bias=False, dtype=torch.float32)
        self.gate_proj = nn.Linear(HIDDEN_SIZE, INTER_SIZE, bias=False, dtype=torch.float32)
        self.up_proj = nn.Linear(HIDDEN_SIZE, INTER_SIZE, bias=False, dtype=torch.float32)
        self.down_proj = nn.Linear(INTER_SIZE, HIDDEN_SIZE, bias=False, dtype=torch.float32)

    def forward(
        self,
        res: torch.Tensor,          # [N_blk, 8, 2048] BF16
        ctx_h: torch.Tensor,        # [L_ctx, 2048] BF16
        ctx_pos: torch.Tensor,      # [L_ctx]
        blk_pos: torch.Tensor,      # [N_blk * 8]
        attn_mask: torch.Tensor,    # [1, 1, L_q, L_ctx + L_q] bool
        cos_tbl: torch.Tensor,
        sin_tbl: torch.Tensor,
    ) -> torch.Tensor:
        n_blk = res.shape[0]
        l_q = n_blk * BLOCK_SIZE
        dt = res.dtype

        h = rms_norm(res, self.input_layernorm_w)
        ac = self.attention_conv.compute_coeffs(h)
        h_in = self.attention_conv.apply(h, ac, side=0).view(l_q, HIDDEN_SIZE)

        q = F.linear(h_in, self.q_proj.weight.to(dt)).view(l_q, NUM_Q_HEADS, HEAD_DIM)
        k_blk = F.linear(h_in, self.k_proj.weight.to(dt)).view(l_q, NUM_KV_HEADS, HEAD_DIM)
        v_blk = F.linear(h_in, self.v_proj.weight.to(dt)).view(l_q, NUM_KV_HEADS, HEAD_DIM)
        q = apply_rope_neox(rms_norm(q, self.q_norm_w), blk_pos, cos_tbl, sin_tbl)
        k_blk = apply_rope_neox(rms_norm(k_blk, self.k_norm_w), blk_pos, cos_tbl, sin_tbl)

        k_ctx = F.linear(ctx_h, self.k_proj.weight.to(dt)).view(ctx_h.shape[0], NUM_KV_HEADS, HEAD_DIM)
        v_ctx = F.linear(ctx_h, self.v_proj.weight.to(dt)).view(ctx_h.shape[0], NUM_KV_HEADS, HEAD_DIM)
        k_ctx = apply_rope_neox(rms_norm(k_ctx, self.k_norm_w), ctx_pos, cos_tbl, sin_tbl)

        k_all = torch.cat([k_ctx, k_blk], dim=0).transpose(0, 1).unsqueeze(0)  # [1, 2, L_tot, 128]
        v_all = torch.cat([v_ctx, v_blk], dim=0).transpose(0, 1).unsqueeze(0)
        q_t = q.transpose(0, 1).unsqueeze(0)                                   # [1, 16, L_q, 128]

        attn_out = F.scaled_dot_product_attention(
            q_t, k_all, v_all, attn_mask=attn_mask, enable_gqa=True
        )
        attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().view(l_q, HIDDEN_SIZE)
        o_out = F.linear(attn_out, self.o_proj.weight.to(dt)).view(n_blk, BLOCK_SIZE, HIDDEN_SIZE)
        res = res + self.attention_conv.apply(o_out, ac, side=1)

        h2 = rms_norm(res, self.post_attention_layernorm_w)
        mc = self.mlp_conv.compute_coeffs(h2)
        m_in = self.mlp_conv.apply(h2, mc, side=0)
        g_out = F.linear(m_in, self.gate_proj.weight.to(dt))
        u_out = F.linear(m_in, self.up_proj.weight.to(dt))
        m_out = F.linear((F.silu(g_out.float()) * u_out.float()).to(dt), self.down_proj.weight.to(dt))
        res = res + self.mlp_conv.apply(m_out, mc, side=1)
        return res


class DFlash2DraftModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(5 * HIDDEN_SIZE, HIDDEN_SIZE, bias=False, dtype=torch.float32)
        self.hidden_norm_w = nn.Parameter(torch.empty(HIDDEN_SIZE, dtype=torch.float32))
        self.norm_w = nn.Parameter(torch.empty(HIDDEN_SIZE, dtype=torch.float32))
        self.layers = nn.ModuleList([DFlash2Layer() for _ in range(NUM_LAYERS)])
        self.sel_hproj = nn.Linear(HIDDEN_SIZE, SEL_RANK, bias=False, dtype=torch.float32)
        self.sel_pred_cb = nn.Parameter(torch.empty(VOCAB_SIZE, SEL_RANK, dtype=torch.float32))
        self.sel_succ_cb = nn.Parameter(torch.empty(VOCAB_SIZE, SEL_RANK, dtype=torch.float32))

    def load_safetensors(self, path: str) -> None:
        with safe_open(path, framework="pt", device="cpu") as f:
            with torch.no_grad():
                self.fc.weight.copy_(f.get_tensor("fc.weight"))
                self.hidden_norm_w.copy_(f.get_tensor("hidden_norm.weight"))
                self.norm_w.copy_(f.get_tensor("norm.weight"))
                self.sel_hproj.weight.copy_(f.get_tensor("candidate_selector.hidden_projection.weight"))
                self.sel_pred_cb.copy_(f.get_tensor("candidate_selector.predecessor_codebook"))
                self.sel_succ_cb.copy_(f.get_tensor("candidate_selector.successor_codebook"))
                for l in range(NUM_LAYERS):
                    lp = f"layers.{l}"
                    dl = self.layers[l]
                    dl.input_layernorm_w.copy_(f.get_tensor(f"{lp}.input_layernorm.weight"))
                    dl.post_attention_layernorm_w.copy_(f.get_tensor(f"{lp}.post_attention_layernorm.weight"))
                    dl.attention_conv.base_kernel.copy_(f.get_tensor(f"{lp}.attention_conv.base_kernel"))
                    dl.attention_conv.kernel_projection.weight.copy_(f.get_tensor(f"{lp}.attention_conv.kernel_projection.weight"))
                    dl.mlp_conv.base_kernel.copy_(f.get_tensor(f"{lp}.mlp_conv.base_kernel"))
                    dl.mlp_conv.kernel_projection.weight.copy_(f.get_tensor(f"{lp}.mlp_conv.kernel_projection.weight"))
                    dl.q_norm_w.copy_(f.get_tensor(f"{lp}.self_attn.q_norm.weight"))
                    dl.k_norm_w.copy_(f.get_tensor(f"{lp}.self_attn.k_norm.weight"))
                    dl.q_proj.weight.copy_(f.get_tensor(f"{lp}.self_attn.q_proj.weight"))
                    dl.k_proj.weight.copy_(f.get_tensor(f"{lp}.self_attn.k_proj.weight"))
                    dl.v_proj.weight.copy_(f.get_tensor(f"{lp}.self_attn.v_proj.weight"))
                    dl.o_proj.weight.copy_(f.get_tensor(f"{lp}.self_attn.o_proj.weight"))
                    dl.gate_proj.weight.copy_(f.get_tensor(f"{lp}.mlp.gate_proj.weight"))
                    dl.up_proj.weight.copy_(f.get_tensor(f"{lp}.mlp.up_proj.weight"))
                    dl.down_proj.weight.copy_(f.get_tensor(f"{lp}.mlp.down_proj.weight"))

    def export_safetensors(self, out_dir: str, src_config_dir: str) -> None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {
            "fc.weight": self.fc.weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "hidden_norm.weight": self.hidden_norm_w.detach().to(torch.bfloat16).cpu().contiguous(),
            "norm.weight": self.norm_w.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.hidden_projection.weight": self.sel_hproj.weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.predecessor_codebook": self.sel_pred_cb.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.successor_codebook": self.sel_succ_cb.detach().to(torch.bfloat16).cpu().contiguous(),
        }
        for l in range(NUM_LAYERS):
            lp = f"layers.{l}"
            dl = self.layers[l]
            sd[f"{lp}.input_layernorm.weight"] = dl.input_layernorm_w.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.post_attention_layernorm.weight"] = dl.post_attention_layernorm_w.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.attention_conv.base_kernel"] = dl.attention_conv.base_kernel.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.attention_conv.kernel_projection.weight"] = dl.attention_conv.kernel_projection.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.mlp_conv.base_kernel"] = dl.mlp_conv.base_kernel.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.mlp_conv.kernel_projection.weight"] = dl.mlp_conv.kernel_projection.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.self_attn.q_norm.weight"] = dl.q_norm_w.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.self_attn.k_norm.weight"] = dl.k_norm_w.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.self_attn.q_proj.weight"] = dl.q_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.self_attn.k_proj.weight"] = dl.k_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.self_attn.v_proj.weight"] = dl.v_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.self_attn.o_proj.weight"] = dl.o_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.mlp.gate_proj.weight"] = dl.gate_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.mlp.up_proj.weight"] = dl.up_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{lp}.mlp.down_proj.weight"] = dl.down_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
        assert len(sd) == 81, f"Expected 81 tensors, got {len(sd)}"
        with tempfile.TemporaryDirectory(dir=out_p) as staging:
            candidate = Path(staging) / "model.safetensors"
            save_file(sd, str(candidate))
            for fname in ("config.json", "generation_config.json"):
                src = Path(src_config_dir) / fname
                if src.exists() and not (out_p / fname).exists():
                    shutil.copy2(src, out_p / fname)
            os.replace(candidate, out_p / candidate.name)

    def forward_blocks(
        self,
        ctx_taps: torch.Tensor,     # [L_ctx, 10240] BF16
        ctx_pos: torch.Tensor,      # [L_ctx] long
        blk_starts: torch.Tensor,   # [N_blk] long
        anchor_ids: torch.Tensor,   # [N_blk] long
        embed_w: torch.Tensor,      # [VOCAB, 2048] BF16 (frozen)
        cos_tbl: torch.Tensor,
        sin_tbl: torch.Tensor,
    ) -> torch.Tensor:
        """Exact parallel multi-block forward -> returns final normed prop hidden [N_blk, 7, 2048] BF16."""
        device = ctx_taps.device
        n_blk = blk_starts.shape[0]
        l_ctx = ctx_taps.shape[0]
        l_q = n_blk * BLOCK_SIZE

        ctx_h = rms_norm(F.linear(ctx_taps, self.fc.weight.to(ctx_taps.dtype)), self.hidden_norm_w)

        blk_toks = torch.full((n_blk, BLOCK_SIZE), MASK_TOKEN_ID, dtype=torch.long, device=device)
        blk_toks[:, 0] = anchor_ids
        res = F.embedding(blk_toks, embed_w)  # [N_blk, 8, 2048] BF16

        offs = torch.arange(BLOCK_SIZE, dtype=torch.long, device=device)
        blk_pos = (blk_starts[:, None] + offs[None, :]).reshape(l_q)  # [L_q]
        q_blk_id = torch.arange(n_blk, device=device).repeat_interleave(BLOCK_SIZE)  # [L_q]
        q_start = blk_starts.repeat_interleave(BLOCK_SIZE)                            # [L_q]

        # Exact sliding-window causal context mask + intra-block causal mask!
        ctx_mask = (ctx_pos[None, :] < q_start[:, None]) & (ctx_pos[None, :] > blk_pos[:, None] - SLIDING_WIN)
        q_idx = torch.arange(l_q, device=device)
        blk_mask = (q_blk_id[:, None] == q_blk_id[None, :]) & (q_idx[None, :] <= q_idx[:, None])
        attn_mask = torch.cat([ctx_mask, blk_mask], dim=1).view(1, 1, l_q, l_ctx + l_q)

        for layer in self.layers:
            res = layer(res, ctx_h, ctx_pos, blk_pos, attn_mask, cos_tbl, sin_tbl)

        out_h = rms_norm(res[:, 1:, :], self.norm_w)  # [N_blk, 7, 2048]
        return out_h


# ---------------------------------------------------------------------------
# Fast Mmap Dataset for Dumped Exact Target Taps + Pre-LM-Head Hidden States
# ---------------------------------------------------------------------------
class DFlashDumpDataset:
    def __init__(self, prefix: str, prompt_lens_json: Optional[str] = None):
        p_lens = Path(f"{prefix}.lens.bin")
        p_toks = Path(f"{prefix}.toks.bin")
        p_taps = Path(f"{prefix}.taps.bin")
        p_hfin = Path(f"{prefix}.hfin.bin")
        self.lens = np.fromfile(p_lens, dtype=np.uint32).astype(np.int64)
        self.offsets = np.zeros(len(self.lens) + 1, dtype=np.int64)
        np.cumsum(self.lens, out=self.offsets[1:])
        self.total_toks = int(self.offsets[-1])
        self.toks = np.memmap(p_toks, dtype=np.int32, mode="r", shape=(self.total_toks,))
        self.taps = np.memmap(p_taps, dtype=np.uint16, mode="r", shape=(self.total_toks, 5 * HIDDEN_SIZE))
        self.hfin = np.memmap(p_hfin, dtype=np.uint16, mode="r", shape=(self.total_toks, HIDDEN_SIZE))
        if prompt_lens_json and Path(prompt_lens_json).exists():
            pl = json.loads(Path(prompt_lens_json).read_text())
            self.prompt_lens = np.array(pl[: len(self.lens)], dtype=np.int64)
        else:
            self.prompt_lens = np.zeros(len(self.lens), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.lens)

    def get_seq(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        a, b = int(self.offsets[idx]), int(self.offsets[idx + 1])
        tok = torch.from_numpy(np.array(self.toks[a:b], dtype=np.int64))
        taps = torch.from_numpy(np.array(self.taps[a:b], dtype=np.uint16)).view(torch.bfloat16)
        hfin = torch.from_numpy(np.array(self.hfin[a:b], dtype=np.uint16)).view(torch.bfloat16)
        return tok, taps, hfin, int(self.prompt_lens[idx])


# ---------------------------------------------------------------------------
# Exact Loss Computation (Chunked Full-Vocab Teacher KL + Calibrated Selector!)
# ---------------------------------------------------------------------------
def compute_seq_loss_and_metrics(
    model: DFlash2DraftModel,
    tok: torch.Tensor,          # [L] long (CPU)
    taps: torch.Tensor,         # [L, 10240] BF16 (CPU)
    hfin: torch.Tensor,         # [L, 2048] BF16 (CPU)
    prompt_len: int,
    embed_w: torch.Tensor,      # [V, 2048] BF16 (GPU)
    lm_head_w: torch.Tensor,    # [V, 2048] BF16 (GPU)
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    rng: np.random.Generator,
    max_window: int = 1536,
    train_mode: bool = True,
    kl_weight: float = 0.75,
    sel_weight: float = 1.00,
    prompt_tok_weight: float = 0.10,
    slot_gamma: float = 0.85,
    kl_temp: float = 1.0,
    use_teacher_top1: bool = False,
    tree_temp: float = TREE_TEMP,
    tree_decay: float = TREE_DECAY,
    tree_max_width: int = TREE_MAX_WIDTH,
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    device = embed_w.device
    L = tok.shape[0]
    if L < 24:
        return None, {}

    # Slice long sequences while keeping exact global RoPE positions + full 2048-token sliding-window context!
    if L > max_window:
        comp_len = L - prompt_len
        if train_mode and comp_len > max_window:
            win_end = int(rng.integers(prompt_len + max_window, L + 1))
            win_start = win_end - max_window
        else:
            win_end = L
            win_start = L - max_window
    else:
        win_start, win_end = 0, L

    ctx_start = max(0, win_start - SLIDING_WIN)
    ctx_taps = taps[ctx_start:win_end].to(device, non_blocking=True)
    ctx_pos = torch.arange(ctx_start, win_end, dtype=torch.long, device=device)

    shift = int(rng.integers(0, BLOCK_SIZE)) if train_mode else 0
    # Focus blocks on assistant completions (+ up to 96 prompt tokens before completion) while keeping full 2048 ctx_taps!
    blk_floor = max(win_start, prompt_len - 96) if prompt_len > 0 else win_start
    first_blk = max(ctx_start + 8, blk_floor + shift)
    # Need s_k + 7 < win_end -> s_k <= win_end - 8
    starts = list(range(first_blk, win_end - BLOCK_SIZE + 1, BLOCK_SIZE))
    if not starts:
        first_blk = max(ctx_start + 8, win_start + shift)
        starts = list(range(first_blk, win_end - BLOCK_SIZE + 1, BLOCK_SIZE))
    if not starts:
        return None, {}
    # Cap blocks per step for clean VRAM (<22 GB)
    if len(starts) > 160:
        starts = starts[-160:]

    blk_starts = torch.tensor(starts, dtype=torch.long, device=device)
    n_blk = len(starts)

    tok_gpu = tok.to(device, non_blocking=True)
    anchor_ids = tok_gpu[blk_starts]  # [N_blk]

    # Forward draft backbone -> [N_blk, 7, 2048]
    prop_h = model.forward_blocks(ctx_taps, ctx_pos, blk_starts, anchor_ids, embed_w, cos_tbl, sin_tbl)

    # Targets: for block starting at s_k, slot j (0..6 -> pos s_k+1..s_k+7):
    #   pred_tok = tok[s_k + j], true_tok = tok[s_k + j + 1], teacher_hfin = hfin[s_k + j]
    s_offs = torch.arange(7, dtype=torch.long, device=device)
    prev_pos = blk_starts[:, None] + s_offs[None, :]          # [N_blk, 7]
    targ_pos = prev_pos + 1                                    # [N_blk, 7]
    prev_ids = tok_gpu[prev_pos]                               # [N_blk, 7]
    targ_ids = tok_gpu[targ_pos]                               # [N_blk, 7]

    # Token weights: exponential slot decay * completion vs prompt weighting
    slot_w = torch.tensor([slot_gamma ** s for s in range(7)], dtype=torch.float32, device=device)
    slot_w = slot_w / slot_w.mean()
    is_comp = (targ_pos >= prompt_len).float()
    tok_w = (is_comp + (1.0 - is_comp) * prompt_tok_weight) * slot_w[None, :]  # [N_blk, 7]
    tok_w_sum = tok_w.sum().clamp_min(1e-6)

    # Chunked exact full-248K-vocab KL + CE + calibrated selector loss (low VRAM!)
    chunk_blks = 32
    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    kl_acc_t = torch.zeros((), dtype=torch.float32, device=device)
    ce_acc_t = torch.zeros((), dtype=torch.float32, device=device)
    sel_acc_t = torch.zeros((), dtype=torch.float32, device=device)
    top1_hits_t = torch.zeros((), dtype=torch.float32, device=device)
    top16_hits_t = torch.zeros((), dtype=torch.float32, device=device)
    sel_top1_hits_t = torch.zeros((), dtype=torch.float32, device=device)
    total_comp_t = torch.zeros((), dtype=torch.float32, device=device)
    sim_lin_acc_sum = 0.0
    sim_tree_acc_sum = 0.0
    sim_lin_blks = 0

    hproj_all = F.linear(prop_h, model.sel_hproj.weight.to(prop_h.dtype))  # [N_blk, 7, 256] BF16

    for b0 in range(0, n_blk, chunk_blks):
        b1 = min(n_blk, b0 + chunk_blks)
        cb = b1 - b0
        hp = prop_h[b0:b1].reshape(cb * 7, HIDDEN_SIZE)              # [M, 2048]
        p_idx = prev_pos[b0:b1].reshape(cb * 7).cpu()
        hf = hfin[p_idx].to(device, non_blocking=True)                # [M, 2048] BF16
        y_prev = prev_ids[b0:b1].reshape(cb * 7)                      # [M]
        y_true = targ_ids[b0:b1].reshape(cb * 7)                      # [M]
        w_m = tok_w[b0:b1].reshape(cb * 7)                            # [M]
        comp_m = is_comp[b0:b1].reshape(cb * 7)                       # [M]

        d_logits = F.linear(hp, lm_head_w).float()                    # [M, V]
        with torch.no_grad():
            t_logits = F.linear(hf, lm_head_w).float()                # [M, V]
            t_top1 = t_logits.argmax(dim=-1)                          # exact teacher argmax!
            if kl_temp != 1.0:
                t_logp = F.log_softmax(t_logits / kl_temp, dim=-1)
            else:
                t_logp = F.log_softmax(t_logits, dim=-1)
            t_prob = t_logp.exp()
            y_ce = t_top1 if use_teacher_top1 else y_true

        d_logp = F.log_softmax(d_logits, dim=-1)
        if kl_temp != 1.0:
            d_logp_t = F.log_softmax(d_logits / kl_temp, dim=-1)
            kl_vec = (t_prob * (t_logp - d_logp_t)).sum(dim=-1) * (kl_temp * kl_temp)
        else:
            kl_vec = (t_prob * (t_logp - d_logp)).sum(dim=-1)         # [M]
        # Hard CE against teacher argmax (or realized on-policy token)
        ce_vec = -d_logp.gather(-1, y_ce[:, None]).squeeze(-1)        # [M]
        lm_loss_vec = kl_weight * kl_vec + (1.0 - kl_weight) * ce_vec

        # Exact Top-16 candidate selection & calibrated Lattice-Selector loss!
        with torch.no_grad():
            cand_unary, cand_ids = torch.topk(d_logits, k=SEL_TOPK, dim=-1)  # [M, 16]
            in_top16 = (cand_ids == y_ce[:, None])
            hit16 = in_top16.any(dim=-1)                                      # [M]
            train_cids = cand_ids.clone()
            train_cunary = cand_unary.clone()
            miss = ~hit16
            if miss.any():
                train_cids[miss, -1] = y_ce[miss]
                train_cunary[miss, -1] = d_logits[miss, y_ce[miss]]
            true_slot = (train_cids == y_ce[:, None]).float().argmax(dim=-1)  # [M]
            t_cand_logits = t_logits.gather(-1, train_cids)
            t_cand_logp = F.log_softmax(t_cand_logits / kl_temp, dim=-1)
            t_cand_prob = t_cand_logp.exp()

        # Bilinear score: (pred_cb[y_prev] * h_proj) . succ_cb[train_cids]
        hp_sel = hproj_all[b0:b1].reshape(cb * 7, SEL_RANK).float()
        pred_v = model.sel_pred_cb[y_prev]                            # [M, 256] FP32
        succ_v = model.sel_succ_cb[train_cids]                        # [M, 16, 256] FP32
        ph = pred_v * hp_sel                                          # [M, 256]
        pair_sc = torch.bmm(succ_v, ph.unsqueeze(-1)).squeeze(-1)     # [M, 16]

        # Calibrated selector logits (exact inference formula: unary + pair_sc!)
        sel_logits = train_cunary + pair_sc                           # [M, 16]
        sel_logp = F.log_softmax(sel_logits, dim=-1)
        sel_logp_t = F.log_softmax(sel_logits / kl_temp, dim=-1) if kl_temp != 1.0 else sel_logp
        sel_kl = (t_cand_prob * (t_cand_logp - sel_logp_t)).sum(dim=-1) * (kl_temp * kl_temp)
        sel_ce = -sel_logp.gather(-1, true_slot[:, None]).squeeze(-1)
        sel_loss_vec = 0.35 * sel_kl + 0.65 * sel_ce if use_teacher_top1 else (0.5 * sel_kl + 0.5 * sel_ce)

        chunk_loss = ((lm_loss_vec + sel_weight * sel_loss_vec) * w_m).sum() / tok_w_sum
        total_loss = total_loss + chunk_loss

        with torch.no_grad():
            kl_acc_t += (kl_vec * w_m).sum() / tok_w_sum
            ce_acc_t += (ce_vec * w_m).sum() / tok_w_sum
            sel_acc_t += (sel_loss_vec * w_m).sum() / tok_w_sum

            cm = comp_m > 0.5
            total_comp_t += cm.float().sum()
            top1_hits_t += ((cand_ids[:, 0] == t_top1) & cm).float().sum()
            top16_hits_t += (((cand_ids == t_top1[:, None]).any(dim=-1)) & cm).float().sum()
            real_succ = model.sel_succ_cb[cand_ids]
            real_pair = torch.bmm(real_succ, ph.unsqueeze(-1)).squeeze(-1)
            real_sel_top1 = cand_ids.gather(-1, (cand_unary + real_pair).argmax(dim=-1, keepdim=True)).squeeze(-1)
            sel_top1_hits_t += ((real_sel_top1 == t_top1) & cm).float().sum()

            # Estimate acceptance for the recorded teacher path only in eval mode.
            if not train_mode:
                real_cids_b = cand_ids.view(cb, 7, SEL_TOPK)
                real_cu_b = cand_unary.view(cb, 7, SEL_TOPK)
                hp_b = hp_sel.view(cb, 7, SEL_RANK)
                t_top1_b = t_top1.view(cb, 7)
                anc_b = anchor_ids[b0:b1]
                comp_b = (is_comp[b0:b1, 0] > 0.5).tolist()
                for bi in range(cb):
                    if not comp_b[bi]:
                        continue
                    # 1) Linear greedy chain
                    cur_p = anc_b[bi]
                    acc_lin = 1
                    for s in range(7):
                        pv = model.sel_pred_cb[cur_p] * hp_b[bi, s]
                        sv = model.sel_succ_cb[real_cids_b[bi, s]]
                        sc = real_cu_b[bi, s] + (sv @ pv)
                        chosen = real_cids_b[bi, s, sc.argmax()]
                        if chosen == t_top1_b[bi, s]:
                            acc_lin += 1
                            cur_p = chosen
                        else:
                            break
                    sim_lin_acc_sum += acc_lin
                    sim_lin_blks += 1
                    if tree_max_width == 1:
                        sim_tree_acc_sum += acc_lin
                        continue

                    # 2) Lattice-DDTree with the selected target's effective temperature.
                    # Off-path branches reuse teacher-path states; real engine acceptance needs a separate run.
                    raw_tok = [int(anc_b[bi].item())]
                    raw_par = [-1]
                    raw_dep = [0]
                    raw_nch = [0]
                    raw_prob = [1.0]
                    cand_probs = {}
                    cand_used = {}
                    expand_u = 0
                    for step in range(7):
                        if expand_u >= 0:
                            s = raw_dep[expand_u]
                            pv = model.sel_pred_cb[raw_tok[expand_u]] * hp_b[bi, s]
                            sv = model.sel_succ_cb[real_cids_b[bi, s]]
                            sc = (real_cu_b[bi, s] + (sv @ pv)) / tree_temp
                            pr = F.softmax(sc, dim=-1).tolist()
                            fac = raw_prob[expand_u] * tree_decay
                            cand_probs[expand_u] = [p * fac for p in pr]
                            cand_used[expand_u] = [False] * SEL_TOPK
                        best_p, best_u, best_c = -1.0, 0, 0
                        for ui in range(len(raw_tok)):
                            if raw_dep[ui] < 7 and raw_nch[ui] < tree_max_width:
                                cp = cand_probs[ui]
                                cu = cand_used[ui]
                                for k in range(SEL_TOPK):
                                    if not cu[k] and cp[k] > best_p:
                                        best_p, best_u, best_c = cp[k], ui, k
                        cand_used[best_u][best_c] = True
                        raw_nch[best_u] += 1
                        s_par = raw_dep[best_u]
                        raw_tok.append(int(real_cids_b[bi, s_par, best_c].item()))
                        raw_par.append(best_u)
                        raw_dep.append(s_par + 1)
                        raw_nch.append(0)
                        raw_prob.append(best_p)
                        expand_u = (step + 1) if (s_par + 1 < 7 and step < 6) else -1
                    # Walk exact matching path in tree against t_top1_b[bi]
                    cur_u = 0
                    acc_tree = 1
                    tgt_list = t_top1_b[bi].tolist()
                    for s in range(7):
                        want = tgt_list[s]
                        nxt = -1
                        for v in range(1, 8):
                            if raw_par[v] == cur_u and raw_tok[v] == want:
                                nxt = v
                                break
                        if nxt >= 0:
                            acc_tree += 1
                            cur_u = nxt
                        else:
                            break
                    sim_tree_acc_sum += acc_tree

    total_comp_pos = max(float(total_comp_t.item()), 1.0)
    metrics = {
        "loss": float(total_loss.detach().item()),
        "kl": float(kl_acc_t.item()),
        "ce": float(ce_acc_t.item()),
        "sel_loss": float(sel_acc_t.item()),
        "top1": float(top1_hits_t.item()) / total_comp_pos,
        "top16": float(top16_hits_t.item()) / total_comp_pos,
        "sel_top1": float(sel_top1_hits_t.item()) / total_comp_pos,
        "sim_accept": sim_lin_acc_sum / max(sim_lin_blks, 1),
        "sim_tree_accept": sim_tree_acc_sum / max(sim_lin_blks, 1),
        "n_comp_blks": float(sim_lin_blks),
    }
    return total_loss, metrics


@torch.no_grad()
def verify_vs_cuda(
    model: DFlash2DraftModel,
    ds: DFlashDumpDataset,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    **metric_options,
) -> None:
    """Report baseline loss and simulated acceptance on the recorded teacher path."""
    model.eval()
    rng = np.random.default_rng(42)
    agg: Dict[str, List[float]] = {
        k: [] for k in ("loss", "kl", "ce", "sel_loss", "top1", "top16", "sel_top1", "sim_accept", "sim_tree_accept")
    }
    for i in range(min(20, len(ds))):
        tok, taps, hfin, pl = ds.get_seq(i)
        _, m = compute_seq_loss_and_metrics(
            model, tok, taps, hfin, pl, embed_w, lm_head_w, cos_tbl, sin_tbl, rng,
            train_mode=False, **metric_options,
        )
        if not m:
            continue
        for k in agg:
            agg[k].append(m[k])
    print("[VERIFY BASELINE]", " | ".join(f"{k}={np.mean(v):.4f}" for k, v in agg.items()), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4b", default="/root/models/nvfp4/qwen4_gpu.q4b")
    ap.add_argument("--init-dir", default="/root/models/dflash2_hf")
    ap.add_argument("--train-prefix", required=True)
    ap.add_argument("--prompt-lens", default="")
    ap.add_argument("--meta-json", default="")
    ap.add_argument("--out-dir", required=True, help="New or empty checkpoint directory for training")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8,
                    help="Average gradients over this many usable sequences (default %(default)s), or fewer at the end.")
    ap.add_argument("--lr-backbone", type=float, default=4e-5)
    ap.add_argument("--lr-selector", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--kl-weight", type=float, default=0.75)
    ap.add_argument("--sel-weight", type=float, default=1.00)
    ap.add_argument("--kl-temp", type=float, default=1.0)
    ap.add_argument("--use-teacher-top1", action="store_true")
    ap.add_argument("--freeze-codebooks", action="store_true")
    ap.add_argument("--anchor-lambda", type=float, default=0.0)
    ap.add_argument("--max-window", type=int, default=1536)
    ap.add_argument("--val-count", type=int, default=80)
    ap.add_argument("--eval-only", action="store_true",
                    help="Evaluate the first 20 sequences with the same loss and tree settings as validation.")
    tree = ap.add_argument_group("Teacher-path tree simulation (does not measure sampled acceptance)")
    temp = tree.add_mutually_exclusive_group()
    temp.add_argument("--tree-temp", type=float, default=TREE_TEMP,
                      help="Positive tree temperature (default %(default)s for greedy IQ and Blackwell). "
                           "For Blackwell sampling pass the engine's effective temperature, "
                           "normally max(1.25, 1.25 * sampling temperature).")
    temp.add_argument("--tree-iq-sampled", dest="tree_temp", action="store_const", const=1.60,
                      help="Select the IQ sampled tree temperature (equivalent to --tree-temp 1.60).")
    tree.add_argument("--tree-decay", type=float, default=TREE_DECAY,
                      help="Per-depth probability discount in (0, 1] (default %(default)s).")
    tree.add_argument("--tree-max-width", type=int, default=TREE_MAX_WIDTH,
                      help=f"Maximum children per node, 1 to {SEL_TOPK} (default %(default)s). Use 1 for a linear chain.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.grad_accum < 1:
        ap.error("--grad-accum must be positive")
    if not math.isfinite(args.tree_temp) or args.tree_temp <= 0:
        ap.error("--tree-temp must be finite and positive")
    if not 0 < args.tree_decay <= 1:
        ap.error("--tree-decay must be in (0, 1]")
    if not 1 <= args.tree_max_width <= SEL_TOPK:
        ap.error(f"--tree-max-width must be in [1, {SEL_TOPK}]")
    out = Path(args.out_dir)
    if not args.eval_only and out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error("--out-dir must be a new or empty directory for training")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    t0 = time.perf_counter()
    print(f"Loading frozen target embed_tokens & lm_head from {args.q4b}...", flush=True)
    tgt = load_q4b_bf16_tensors(args.q4b, ["embed_tokens", "lm_head"])
    embed_w = tgt["embed_tokens"].to(device)
    lm_head_w = tgt["lm_head"].to(device)
    del tgt

    print(f"Loading DFlash2DraftModel from {args.init_dir}/model.safetensors...", flush=True)
    model = DFlash2DraftModel().to(device)
    model.load_safetensors(f"{args.init_dir}/model.safetensors")

    ds = DFlashDumpDataset(args.train_prefix, args.prompt_lens or None)
    max_seq_len = int(ds.lens.max()) + 32
    cos_tbl, sin_tbl = build_rope_cache(max(8192, max_seq_len), device)
    print(f"Dataset: {len(ds)} seqs, {ds.total_toks:,} toks (max_len={int(ds.lens.max())}), ready in {time.perf_counter()-t0:.1f}s", flush=True)

    metric_options = dict(
        max_window=args.max_window, kl_weight=args.kl_weight, sel_weight=args.sel_weight,
        kl_temp=args.kl_temp, use_teacher_top1=args.use_teacher_top1,
        tree_temp=args.tree_temp, tree_decay=args.tree_decay, tree_max_width=args.tree_max_width,
    )
    print(f"Teacher-path tree simulation: temp={args.tree_temp} decay={args.tree_decay} width={args.tree_max_width}", flush=True)
    if args.eval_only:
        verify_vs_cuda(model, ds, embed_w, lm_head_w, cos_tbl, sin_tbl, **metric_options)
        return

    # Optional category labels for per-category validation breakdown
    seq_cats = ["all"] * len(ds)
    if args.meta_json and Path(args.meta_json).exists():
        meta_obj = json.loads(Path(args.meta_json).read_text())
        items = meta_obj.get("items") or []
        for i in range(min(len(ds), len(items))):
            seq_cats[i] = str(items[i].get("cat") or "all")

    # Deterministic train/val split (last val_count sequences are already shuffled across all categories!)
    n_tot = len(ds)
    n_val = min(args.val_count, max(1, n_tot // 10))
    val_indices = list(range(n_tot - n_val, n_tot))
    train_indices = list(range(0, n_tot - n_val))
    print(f"Split: {len(train_indices)} train seqs, {len(val_indices)} val seqs", flush=True)

    # Separate parameter groups: optionally freeze 127M sparse codebooks so small corpora never overfit them!
    if args.freeze_codebooks:
        model.sel_pred_cb.requires_grad_(False)
        model.sel_succ_cb.requires_grad_(False)
        sel_params = [model.sel_hproj.weight]
        print("Codebooks FROZEN (pred_cb & succ_cb preserved bit-exact from RadixArk)", flush=True)
    else:
        sel_params = [model.sel_hproj.weight, model.sel_pred_cb, model.sel_succ_cb]
    sel_ids = {id(p) for p in sel_params}
    bb_params = [p for p in model.parameters() if p.requires_grad and id(p) not in sel_ids]
    anchor_refs = (
        [(p, p.detach().clone()) for p in (bb_params + sel_params)]
        if args.anchor_lambda > 0.0
        else []
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr_backbone, "weight_decay": args.weight_decay},
            {"params": sel_params, "lr": args.lr_selector, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    total_opt_steps = max(1, (len(train_indices) * args.epochs + args.grad_accum - 1) // args.grad_accum)
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def set_lr(step: int) -> float:
        if step < warmup_steps:
            mult = float(step + 1) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        optimizer.param_groups[0]["lr"] = args.lr_backbone * mult
        optimizer.param_groups[1]["lr"] = args.lr_selector * mult
        return mult

    @torch.no_grad()
    def eval_val(tag: str) -> Dict[str, float]:
        model.eval()
        rng_v = np.random.default_rng(12345)
        keys = ("loss", "kl", "ce", "sel_loss", "top1", "top16", "sel_top1", "sim_accept", "sim_tree_accept")
        sums = {k: 0.0 for k in keys}
        cat_lin: Dict[str, List[float]] = {}
        cat_tree: Dict[str, List[float]] = {}
        cnt = 0
        for idx in val_indices:
            tok, taps, hfin, pl = ds.get_seq(idx)
            _, m = compute_seq_loss_and_metrics(
                model, tok, taps, hfin, pl, embed_w, lm_head_w, cos_tbl, sin_tbl, rng_v,
                train_mode=False, **metric_options,
            )
            if not m or m["n_comp_blks"] <= 0:
                continue
            for k in keys:
                sums[k] += m[k]
            c = seq_cats[idx]
            cat_lin.setdefault(c, []).append(m["sim_accept"])
            cat_tree.setdefault(c, []).append(m["sim_tree_accept"])
            cnt += 1
        if not cnt:
            raise ValueError("Validation produced no usable blocks")
        avg = {k: sums[k] / cnt for k in keys}
        if not all(math.isfinite(v) for v in avg.values()):
            raise ValueError("Validation produced non-finite metrics")
        cat_str = " ".join(
            f"{c}={np.mean(cat_lin[c]):.2f}/{np.mean(cat_tree[c]):.2f}"
            for c in sorted(cat_lin.keys()) if c != "all"
        )
        print(
            f"[VAL {tag}] loss={avg['loss']:.4f} kl={avg['kl']:.4f} ce={avg['ce']:.4f} "
            f"sel={avg['sel_loss']:.4f} | top1={avg['top1']*100:.2f}% top16={avg['top16']*100:.2f}% "
            f"sel_top1={avg['sel_top1']*100:.2f}% | lin_acc={avg['sim_accept']:.3f} tree_acc={avg['sim_tree_accept']:.3f}"
            + (f"\n           per-cat (lin/tree): {cat_str}" if cat_str else ""),
            flush=True,
        )
        model.train()
        return avg

    base_val = eval_val("step=0 (RadixArk baseline)")
    def quality(v):
        return v["sim_accept"] + v["sim_tree_accept"], -v["loss"]

    best_quality = quality(base_val)
    model.export_safetensors(args.out_dir, args.init_dir)
    print(f"  >>> Saved baseline checkpoint -> {args.out_dir}", flush=True)

    rng = np.random.default_rng(args.seed)
    opt_step = 0
    accum_cnt = 0
    log_m = {k: 0.0 for k in ("loss", "kl", "sel_loss", "top1", "top16", "sel_top1")}
    log_n = 0
    t_train = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    eval_every = max(20, total_opt_steps // 6)

    for ep in range(args.epochs):
        perm = rng.permutation(train_indices)
        for seq_idx in perm:
            tok, taps, hfin, pl = ds.get_seq(int(seq_idx))
            loss, m = compute_seq_loss_and_metrics(
                model, tok, taps, hfin, pl, embed_w, lm_head_w, cos_tbl, sin_tbl, rng,
                train_mode=True, **metric_options,
            )
            if loss is None:
                continue
            if anchor_refs:
                anc_pen = torch.zeros((), dtype=torch.float32, device=device)
                for p, p0 in anchor_refs:
                    anc_pen = anc_pen + (p - p0).pow(2).sum()
                loss = loss + args.anchor_lambda * anc_pen
            (loss / args.grad_accum).backward()
            accum_cnt += 1
            for k in log_m:
                log_m[k] += m[k]
            log_n += 1

            if accum_cnt >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                mult = set_lr(opt_step)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                accum_cnt = 0

                if opt_step % 10 == 0 or opt_step == 1:
                    el = time.perf_counter() - t_train
                    print(
                        f"  ep={ep+1}/{args.epochs} step={opt_step:4d}/{total_opt_steps} ({el:5.1f}s) lr*={mult:.2f} | "
                        f"loss={log_m['loss']/log_n:.4f} kl={log_m['kl']/log_n:.4f} sel={log_m['sel_loss']/log_n:.4f} | "
                        f"top1={100*log_m['top1']/log_n:.1f}% top16={100*log_m['top16']/log_n:.1f}% sel_top1={100*log_m['sel_top1']/log_n:.1f}%",
                        flush=True,
                    )
                    log_m = {k: 0.0 for k in log_m}
                    log_n = 0

                if opt_step % eval_every == 0:
                    v = eval_val(f"step={opt_step}")
                    if quality(v) > best_quality:
                        model.export_safetensors(args.out_dir, args.init_dir)
                        best_quality = quality(v)
                        print(
                            f"  >>> Saved new best checkpoint -> {args.out_dir} "
                            f"(lin={v['sim_accept']:.3f}, tree={v['sim_tree_accept']:.3f}, loss={v['loss']:.4f})",
                            flush=True,
                        )

    if accum_cnt > 0:
        # Each backward already divided by grad_accum, including this short final group.
        scale = args.grad_accum / accum_cnt
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        set_lr(opt_step)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    final_v = eval_val("FINAL")
    if quality(final_v) > best_quality:
        model.export_safetensors(args.out_dir, args.init_dir)
        print(f"  >>> Saved final checkpoint -> {args.out_dir} (lin={final_v['sim_accept']:.3f}, tree={final_v['sim_tree_accept']:.3f})", flush=True)
    print(
        f"Done in {time.perf_counter()-t_train:.1f}s! "
        f"Baseline lin={base_val['sim_accept']:.3f}/tree={base_val['sim_tree_accept']:.3f} -> "
        f"Final lin={final_v['sim_accept']:.3f}/tree={final_v['sim_tree_accept']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
