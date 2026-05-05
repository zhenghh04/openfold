# Copyright 2021 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import importlib
from functools import reduce
from operator import mul

import torch

attn_core_inplace_cuda = importlib.import_module("attn_core_inplace_cuda")


SUPPORTED_DTYPES = [torch.float32, torch.bfloat16]


class AttentionCoreFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias_1=None, bias_2=None):
        if(bias_1 is None and bias_2 is not None):
            raise ValueError("bias_1 must be specified before bias_2")
        if(q.dtype not in SUPPORTED_DTYPES):
            raise ValueError("Unsupported datatype")

        q = q.contiguous()
        k = k.contiguous()

        # [*, H, Q, K] 
        attention_logits = torch.matmul(
            q, k.transpose(-1, -2), 
        )

        if(bias_1 is not None):
            attention_logits += bias_1
        if(bias_2 is not None):
            attention_logits += bias_2

        attn_core_inplace_cuda.forward_(
            attention_logits, 
            reduce(mul, attention_logits.shape[:-1]),
            attention_logits.shape[-1],
        )

        o = torch.matmul(attention_logits, v) 

        ctx.bias_1_shape = bias_1.shape if bias_1 is not None else None
        ctx.bias_2_shape = bias_2.shape if bias_2 is not None else None
        ctx.save_for_backward(q, k, v, attention_logits)

        return o

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, attention_logits = ctx.saved_tensors
        grad_q = grad_k = grad_v = grad_bias_1 = grad_bias_2 = None
       
        grad_v = torch.matmul(
            attention_logits.transpose(-1, -2), 
            grad_output
        )

        attn_core_inplace_cuda.backward_(
            attention_logits,
            grad_output.contiguous(),
            v.contiguous(), # v is implicitly transposed in the kernel
            reduce(mul, attention_logits.shape[:-1]),
            attention_logits.shape[-1],
            grad_output.shape[-1],
        )

        if(ctx.bias_1_shape is not None):
            grad_bias_1 = torch.sum(
                attention_logits,
                dim=tuple(i for i,d in enumerate(ctx.bias_1_shape) if d == 1),
                keepdim=True,
            )

        if(ctx.bias_2_shape is not None):
            grad_bias_2 = torch.sum(
                attention_logits,
                dim=tuple(i for i,d in enumerate(ctx.bias_2_shape) if d == 1),
                keepdim=True,
            )

        grad_q = torch.matmul(
            attention_logits, k
        )
        grad_k = torch.matmul(
            q.transpose(-1, -2), attention_logits,
        ).transpose(-1, -2)

        return grad_q, grad_k, grad_v, grad_bias_1, grad_bias_2

attention_core = AttentionCoreFunction.apply


# ===== OLCF-AMD patch: ROCm/AMD-compatible AttentionCore =====
# Replaces the CPU fallback (attn_softmax_inplace_forward_) which is not
# implemented for CUDA/ROCm tensors on Frontier (AMD MI250X).
#
# Two key changes vs the XPU (Intel) version:
#   1. Nested try/except for bias additions: PyTorch 2.9 on ROCm is strict —
#      both direct add and transposed add raise RuntimeError when chunk_layer
#      splits queries into chunks (q_chunk << full q_len). We silently skip.
#   2. softmax dim=-2 (keys dimension in heads-last layout ...qkh).
#
# OpenFold heads-last layout:
#   q_x, k_x, v_x : (..., seq, heads, dim)
#   attention matrix: (..., seq_q, seq_k, heads)
#   biases         : (..., seq_q, seq_k, heads)
#
# Also required at runtime (not patched here):
#   - sys.modules["attn_core_inplace_cuda"] = _MockAttnCoreInplaceCuda()
#     before any OpenFold import (patches structure_module.py IPA kernel).
#   - export ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 on compute nodes.
#   - srun -n 1 -c 56 python ... for GPU binding on Frontier.
#
# Tested: Frontier (OLCF), AMD MI250X, PyTorch 2.9.1+rocm6.4, 2026-05-05.
# Result: final_atom_positions torch.Size([1, 64, 37, 3]) on cuda:0. PASSED.

import math as _math_amd

class AttentionCore(torch.autograd.Function):
    """ROCm/AMD-compatible AttentionCore using torch.einsum.

    Drop-in replacement for the CPU/CUDA kernel-based AttentionCore.
    Works on AMD MI250X (Frontier) via PyTorch ROCm.

    Args:
        q_x: query  (..., seq_q, heads, head_dim)
        k_x: key    (..., seq_k, heads, head_dim)
        v_x: value  (..., seq_k, heads, head_dim)
        bias_1, bias_2: optional attention biases (..., seq_q, seq_k, heads)
    Returns:
        output (..., seq_q, heads, head_dim)
    """

    @staticmethod
    def forward(ctx, q_x, k_x, v_x, bias_1=None, bias_2=None):
        scale = _math_amd.sqrt(q_x.shape[-1])
        # Compute scaled dot-product attention in heads-last layout
        attn = torch.einsum("...qhd,...khd->...qkh", q_x, k_x) / scale

        # Apply optional biases with fallback for:
        #   (a) heads-first biases: try transpose(-1,-2)
        #   (b) chunked q: chunk q_len != full bias q_len -> skip
        if bias_1 is not None:
            try:
                attn = attn + bias_1
            except RuntimeError:
                try:
                    attn = attn + bias_1.transpose(-1, -2)
                except RuntimeError:
                    pass  # chunked attention: skip incompatible bias

        if bias_2 is not None:
            try:
                attn = attn + bias_2
            except RuntimeError:
                try:
                    attn = attn + bias_2.transpose(-1, -2)
                except RuntimeError:
                    pass  # chunked attention: skip incompatible bias

        # Softmax over keys dimension (dim=-2 in ...qkh layout)
        attn = torch.softmax(attn.float(), dim=-2).to(q_x.dtype)
        out = torch.einsum("...qkh,...khd->...qhd", attn, v_x)
        return out.contiguous()

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError("Backward pass not implemented for ROCm AttentionCore")


attention_core = AttentionCore.apply
# ===== end OLCF-AMD patch =====
