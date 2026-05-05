"""
XPU Compatibility Utilities for Intel Ponte Vecchio (PVC)
ALCF Aurora and Sunspot systems — 2026-05-05

Usage before importing openfold:
    from openfold.utils.xpu_compat import enable_xpu_compat
    enable_xpu_compat()
    # Then import and use openfold normally
"""

import sys
import math
import torch


class _MockAttnCoreInplaceCuda:
    """Replace attn_core_inplace_cuda with an XPU-compatible softmax.

    OpenFold's InvariantPointAttention (structure module) calls
    attn_core_inplace_cuda.forward_(a, ...) to apply in-place softmax.
    This mock redirects to standard torch.softmax on any device.
    """

    @staticmethod
    def forward_(a, *args):
        """In-place softmax over the last dimension."""
        a.copy_(torch.softmax(a.float(), dim=-1).to(a.dtype))


def enable_xpu_compat():
    """Enable Intel XPU compatibility for OpenFold.

    Must be called BEFORE importing any openfold module.
    Intercepts the attn_core_inplace_cuda C extension and replaces
    it with a pure-PyTorch implementation that runs on XPU.

    Example::

        from openfold.utils.xpu_compat import enable_xpu_compat
        enable_xpu_compat()

        from openfold.config import model_config
        from openfold.model.model import AlphaFold
        # ... rest of your code
    """
    if 'attn_core_inplace_cuda' not in sys.modules:
        sys.modules['attn_core_inplace_cuda'] = _MockAttnCoreInplaceCuda()


def get_xpu_device():
    """Return the best available device: xpu:0 > cpu."""
    if torch.xpu.is_available():
        return torch.device('xpu:0')
    return torch.device('cpu')


def redirect_cuda_to_xpu():
    """Redirect explicit .cuda() calls to XPU (for models with hardcoded .cuda()).

    Warning: This patches torch.Tensor.cuda globally. Use with care.
    """
    _device = get_xpu_device()

    def _to_xpu(self, *args, **kwargs):
        return self.to(_device)

    torch.Tensor.cuda = _to_xpu
